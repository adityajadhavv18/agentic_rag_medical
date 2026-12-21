/**
 * "More detail": a one-click follow-up under the latest answer. It sends this exact message; the agent's
 * history-aware rewrite turns it into a full question about the topic ("...about IPV in more detail").
 *
 * No loops: an answer whose question was this message never offers the button again. Because the rule is read
 * from the saved messages, it holds after a reload too. After the student types their own question, its answer
 * offers the button again.
 */
export const MORE_DETAIL_TEXT = "Please explain this in more detail.";

export function isMoreDetailRequest(text: string | null | undefined): boolean {
  return (text ?? "").trim() === MORE_DETAIL_TEXT;
}
