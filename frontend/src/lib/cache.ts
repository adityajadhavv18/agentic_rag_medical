/** Small helpers to change one message inside the cached conversation. */
import type { QueryClient } from "@tanstack/react-query";
import type { ConversationDetail, Message } from "@/types";

export function patchMessage(qc: QueryClient, conversationId: string, messageId: string, patch: Partial<Message>) {
  qc.setQueryData<ConversationDetail>(["conversation", conversationId], (d) =>
    d ? { ...d, messages: d.messages.map((m) => (m.id === messageId ? { ...m, ...patch } : m)) } : d,
  );
}
