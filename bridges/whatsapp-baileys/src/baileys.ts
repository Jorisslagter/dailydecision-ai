import {
  makeWASocket,
  useMultiFileAuthState,
  DisconnectReason,
  fetchLatestBaileysVersion,
  makeCacheableSignalKeyStore,
  type WASocket,
  type BaileysEventMap,
} from "@whiskeysockets/baileys";
// Boom is a transitive dep from Baileys, cast error to access output.statusCode

import qrcode from "qrcode-terminal";
import pino from "pino";
import type { MessageEvent, ConnectionEvent, ReadyEvent } from "./protocol.js";

const logger = pino({ level: "warn" });

export type BaileysCallback = (
  event: MessageEvent | ConnectionEvent | ReadyEvent
) => void;

interface BaileysOptions {
  authDir: string;
  onEvent: BaileysCallback;
}

export class BaileysClient {
  private sock: WASocket | null = null;
  private authDir: string;
  private onEvent: BaileysCallback;
  private shouldReconnect = true;

  constructor(opts: BaileysOptions) {
    this.authDir = opts.authDir;
    this.onEvent = opts.onEvent;
  }

  async connect(): Promise<void> {
    const { state, saveCreds } = await useMultiFileAuthState(this.authDir);
    const { version } = await fetchLatestBaileysVersion();

    this.sock = makeWASocket({
      version,
      auth: {
        creds: state.creds,
        keys: makeCacheableSignalKeyStore(state.keys, logger),
      },
      logger,
      printQRInTerminal: false,
      generateHighQualityLinkPreview: false,
    });

    // Auth state persistence
    this.sock.ev.on("creds.update", saveCreds);

    // Connection updates
    this.sock.ev.on("connection.update", (update) => {
      const { connection, lastDisconnect, qr } = update;

      if (qr) {
        qrcode.generate(qr, { small: true });
        this.onEvent({
          type: "connection",
          data: { status: "connecting", qr },
        });
      }

      if (connection === "open") {
        const phone = this.sock?.user?.id?.split(":")[0] ?? "unknown";
        this.onEvent({ type: "connection", data: { status: "open" } });
        this.onEvent({ type: "ready", data: { phone } });
      }

      if (connection === "close") {
        const statusCode = (lastDisconnect?.error as any)?.output?.statusCode as number | undefined;
        const loggedOut = statusCode === DisconnectReason.loggedOut;

        if (loggedOut) {
          this.onEvent({
            type: "connection",
            data: { status: "logged_out" },
          });
          this.shouldReconnect = false;
        } else {
          this.onEvent({ type: "connection", data: { status: "close" } });
          if (this.shouldReconnect) {
            console.log(
              `[bridge] Connection closed (code ${statusCode}), reconnecting in 3s...`
            );
            setTimeout(() => this.connect(), 3000);
          }
        }
      }
    });

    // Incoming messages
    this.sock.ev.on("messages.upsert", ({ messages, type }) => {
      if (type !== "notify") return;

      for (const msg of messages) {
        if (!msg.message || msg.key.fromMe) continue;

        const text = this.extractText(msg);
        if (!text) continue;

        const jid = msg.key.remoteJid ?? "";
        const isGroup = jid.endsWith("@g.us");
        const participant = msg.key.participant ?? jid;

        this.onEvent({
          type: "message",
          data: {
            id: msg.key.id ?? "",
            jid: isGroup ? participant : jid,
            pushName: msg.pushName ?? "",
            text,
            timestamp: typeof msg.messageTimestamp === "number"
              ? msg.messageTimestamp
              : Date.now() / 1000,
            isGroup,
            groupJid: isGroup ? jid : null,
            groupSubject: null, // Resolved lazily if needed
          },
        });
      }
    });
  }

  private extractText(msg: BaileysEventMap["messages.upsert"]["messages"][0]): string | null {
    const m = msg.message;
    if (!m) return null;
    return (
      m.conversation ??
      m.extendedTextMessage?.text ??
      m.imageMessage?.caption ??
      m.videoMessage?.caption ??
      null
    );
  }

  async sendMessage(jid: string, text: string): Promise<void> {
    if (!this.sock) throw new Error("Not connected");
    await this.sock.sendMessage(jid, { text });
  }

  async sendPresence(jid: string, state: "composing" | "available"): Promise<void> {
    if (!this.sock) return;
    if (state === "composing") {
      await this.sock.sendPresenceUpdate("composing", jid);
    } else {
      await this.sock.sendPresenceUpdate("available", jid);
    }
  }

  async markRead(jid: string, messageIds: string[]): Promise<void> {
    if (!this.sock) return;
    await this.sock.readMessages(
      messageIds.map((id) => ({ remoteJid: jid, id, participant: undefined }))
    );
  }

  async disconnect(): Promise<void> {
    this.shouldReconnect = false;
    if (this.sock) {
      await this.sock.logout().catch(() => {});
      this.sock.end(undefined);
      this.sock = null;
    }
  }

  shutdown(): void {
    this.shouldReconnect = false;
    if (this.sock) {
      this.sock.end(undefined);
      this.sock = null;
    }
  }
}
