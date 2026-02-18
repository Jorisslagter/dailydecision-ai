import {
  makeWASocket,
  useMultiFileAuthState,
  DisconnectReason,
  fetchLatestBaileysVersion,
  makeCacheableSignalKeyStore,
  downloadMediaMessage,
  type WASocket,
  type BaileysEventMap,
  type MessageUpsertEvent,
} from "@whiskeysockets/baileys";
import { writeFileSync, mkdirSync, existsSync } from "fs";
import { join, dirname } from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

import qrcode from "qrcode-terminal";
import pino from "pino";
import type { MessageEvent, ConnectionEvent, ReadyEvent, SendMedia } from "./protocol.js";

const logger = pino({ level: "warn" });

// Media directory for temporary storage
const MEDIA_DIR = join(__dirname, "..", "media");
if (!existsSync(MEDIA_DIR)) {
  mkdirSync(MEDIA_DIR, { recursive: true });
}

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
    this.sock.ev.on("messages.upsert", async ({ messages, type }) => {
      if (type !== "notify") return;

      for (const msg of messages) {
        if (!msg.message || msg.key.fromMe) continue;

        const text = this.extractText(msg);
        // Extract media info first (async)
        const mediaInfo = await this.extractMedia(msg);
        
        // Skip messages without text OR media (no text + no media = ignore)
        if (!text && !mediaInfo) continue;

        const jid = msg.key.remoteJid ?? "";
        const isGroup = jid.endsWith("@g.us");
        const participant = msg.key.participant ?? jid;

        // Extract quoted message text if this is a reply
        const m = this.unwrapMessage(msg);
        const contextInfo = m?.extendedTextMessage?.contextInfo;
        const quotedText = contextInfo?.quotedMessage?.conversation
          || contextInfo?.quotedMessage?.extendedTextMessage?.text
          || undefined;

        this.onEvent({
          type: "message",
          data: {
            id: msg.key.id ?? "",
            jid: isGroup ? participant : jid,
            pushName: msg.pushName ?? "",
            text: text ?? "",
            timestamp: typeof msg.messageTimestamp === "number"
              ? msg.messageTimestamp
              : Date.now() / 1000,
            isGroup,
            groupJid: isGroup ? jid : null,
            groupSubject: null, // Resolved lazily if needed
            quotedText,
            ...mediaInfo,
          },
        });
      }
    });
  }

  /** Unwrap message wrappers (ephemeral, viewOnce, etc.) to get the actual message content. */
  private unwrapMessage(msg: BaileysEventMap["messages.upsert"]["messages"][0]): any {
    let m: any = msg.message;
    if (!m) return null;
    // Peel off wrapper layers used by disappearing messages, view-once, etc.
    if (m.ephemeralMessage?.message) m = m.ephemeralMessage.message;
    if (m.viewOnceMessage?.message) m = m.viewOnceMessage.message;
    if (m.viewOnceMessageV2?.message) m = m.viewOnceMessageV2.message;
    if (m.documentWithCaptionMessage?.message) m = m.documentWithCaptionMessage.message;
    return m;
  }

  private extractText(msg: BaileysEventMap["messages.upsert"]["messages"][0]): string | null {
    const m = this.unwrapMessage(msg);
    if (!m) return null;
    // Only extract text from conversation or extendedTextMessage (not media captions)
    // Use || instead of ?? because protobuf defaults string fields to "" (not undefined)
    return m.conversation || m.extendedTextMessage?.text || null;
  }

  private async extractMedia(msg: BaileysEventMap["messages.upsert"]["messages"][0]): Promise<{
    hasMedia: boolean;
    mediaType?: "image" | "video" | "audio" | "document" | "sticker";
    mediaMimeType?: string;
    mediaCaption?: string;
    mediaFileName?: string;
    mediaData?: string; // base64 encoded
    mediaSize?: number;
    mediaWidth?: number;
    mediaHeight?: number;
    mediaDuration?: number;
  } | null> {
    const m = this.unwrapMessage(msg);
    if (!m) return null;

    // Check various media message types
    const msgTypes = [
      { key: "imageMessage", type: "image" as const },
      { key: "videoMessage", type: "video" as const },
      { key: "audioMessage", type: "audio" as const },
      { key: "stickerMessage", type: "sticker" as const },
      { key: "documentMessage", type: "document" as const },
    ];

    for (const { key, type } of msgTypes) {
      const mediaMsg = (m as any)[key];
      if (mediaMsg) {
        // Download media
        let mediaData: string | undefined;
        let mediaSize = 0;
        let mediaWidth = 0;
        let mediaHeight = 0;
        let mediaDuration = 0;

        try {
          const buffer = await downloadMediaMessage(msg, "buffer");
          if (buffer) {
            mediaData = buffer.toString("base64");
            mediaSize = buffer.length;

            // Get dimensions for images/video
            if (type === "image" || type === "video" || type === "sticker") {
              // Try to get dimensions from mediaMsg
              mediaWidth = (mediaMsg as any).width || 0;
              mediaHeight = (mediaMsg as any).height || 0;
            }

            // Get duration for audio/video
            if (type === "audio" || type === "video") {
              mediaDuration = (mediaMsg as any).seconds || 0;
            }
          }
        } catch (err) {
          console.error("[bridge] Failed to download media:", err);
        }

        return {
          hasMedia: true,
          mediaType: type,
          mediaMimeType: mediaMsg.mimetype ?? "application/octet-stream",
          mediaCaption: mediaMsg.caption ?? undefined,
          mediaFileName: mediaMsg.fileName ?? undefined,
          mediaData,
          mediaSize,
          mediaWidth: mediaWidth || undefined,
          mediaHeight: mediaHeight || undefined,
          mediaDuration: mediaDuration || undefined,
        };
      }
    }

    return null;
  }

  async downloadMedia(msg: BaileysEventMap["messages.upsert"]["messages"][0]): Promise<Buffer | null> {
    if (!this.sock) return null;
    try {
      const buffer = await downloadMediaMessage(msg, "buffer");
      return buffer;
    } catch (err) {
      console.error("[bridge] Failed to download media:", err);
      return null;
    }
  }

  async sendMessage(jid: string, text: string, quotedId?: string): Promise<void> {
    if (!this.sock) throw new Error("Not connected");
    const opts = quotedId
      ? { quoted: { key: { remoteJid: jid, id: quotedId }, message: {} } as any }
      : undefined;
    await this.sock.sendMessage(jid, { text }, opts);
  }

  // Max 16MB base64 payload (~12MB decoded)
  private static readonly MAX_MEDIA_BYTES = 16 * 1024 * 1024;

  private static readonly ALLOWED_MIMETYPES = new Set([
    // Image
    "image/jpeg", "image/png", "image/gif", "image/webp",
    // Video
    "video/mp4", "video/3gpp",
    // Audio
    "audio/ogg", "audio/mpeg", "audio/mp4", "audio/aac", "audio/amr",
    "audio/ogg; codecs=opus",
    // Document
    "application/pdf", "application/msword", "application/zip",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "text/plain", "text/csv",
    // Sticker
    "image/webp",
  ]);

  async sendMedia(jid: string, media: SendMedia, quotedId?: string): Promise<void> {
    if (!this.sock) throw new Error("Not connected");

    // Validate base64: only allow valid base64 characters
    if (!/^[A-Za-z0-9+/\n\r]*={0,2}$/.test(media.data)) {
      throw new Error("Invalid base64 data");
    }

    // Size check on base64 string (base64 is ~33% larger than raw)
    if (media.data.length > BaileysClient.MAX_MEDIA_BYTES) {
      throw new Error(
        `Media too large: ${(media.data.length / 1024 / 1024).toFixed(1)}MB exceeds 16MB limit`
      );
    }

    // Mimetype whitelist
    const normalizedMime = media.mimetype.split(";")[0].trim().toLowerCase();
    if (!BaileysClient.ALLOWED_MIMETYPES.has(normalizedMime) &&
        !BaileysClient.ALLOWED_MIMETYPES.has(media.mimetype.toLowerCase())) {
      throw new Error(`Unsupported mimetype: ${media.mimetype}`);
    }

    const buffer = Buffer.from(media.data, "base64");
    const opts = quotedId
      ? { quoted: { key: { remoteJid: jid, id: quotedId }, message: {} } as any }
      : undefined;

    switch (media.type) {
      case "image":
        await this.sock.sendMessage(jid, {
          image: buffer,
          mimetype: media.mimetype,
          caption: media.caption,
        }, opts);
        break;

      case "video":
        await this.sock.sendMessage(jid, {
          video: buffer,
          mimetype: media.mimetype,
          caption: media.caption,
        }, opts);
        break;

      case "audio":
        await this.sock.sendMessage(jid, {
          audio: buffer,
          mimetype: media.mimetype,
          ptt: media.ptt ?? false,
        }, opts);
        break;

      case "document":
        await this.sock.sendMessage(jid, {
          document: buffer,
          mimetype: media.mimetype,
          fileName: media.filename ?? "document",
        }, opts);
        break;

      case "sticker":
        await this.sock.sendMessage(jid, {
          sticker: buffer,
          mimetype: media.mimetype,
        }, opts);
        break;

      default:
        throw new Error(`Unknown media type: ${media.type}`);
    }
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
