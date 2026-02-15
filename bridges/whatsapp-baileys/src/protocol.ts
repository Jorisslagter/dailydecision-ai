/** Messages from Bridge -> Python adapter */

export interface ReadyEvent {
  type: "ready";
  data: { phone: string };
}

export interface ConnectionEvent {
  type: "connection";
  data: {
    status: "connecting" | "open" | "close" | "logged_out";
    qr?: string;
  };
}

export interface MessageEvent {
  type: "message";
  data: {
    id: string;
    jid: string;
    pushName: string;
    text: string;
    timestamp: number;
    isGroup: boolean;
    groupJid: string | null;
    groupSubject: string | null;
    hasMedia?: boolean;
    mediaType?: "image" | "video" | "audio" | "document" | "sticker";
    mediaUrl?: string;
    mediaMimeType?: string;
    mediaCaption?: string;
    mediaFileName?: string;
    mediaData?: string; // base64 encoded
    mediaSize?: number;
    mediaWidth?: number;
    mediaHeight?: number;
    mediaDuration?: number;
  };
}

export interface SendAckEvent {
  type: "send_ack";
  id: string;
  success: boolean;
  error?: string;
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export interface HeartbeatEvent {
  type: "heartbeat";
}

export type BridgeEvent =
  | ReadyEvent
  | ConnectionEvent
  | MessageEvent
  | SendAckEvent
  | ErrorEvent
  | HeartbeatEvent;

/** Messages from Python adapter -> Bridge */

export interface SendCommand {
  type: "send";
  id: string;
  jid: string;
  text: string;
}

export interface PresenceCommand {
  type: "presence";
  jid: string;
  state: "composing" | "available";
}

export interface ReadCommand {
  type: "read";
  jid: string;
  messageIds: string[];
}

export interface ShutdownCommand {
  type: "shutdown";
}

export interface AuthCommand {
  type: "auth";
  token: string;
}

export type AdapterCommand =
  | SendCommand
  | PresenceCommand
  | ReadCommand
  | ShutdownCommand
  | AuthCommand;
