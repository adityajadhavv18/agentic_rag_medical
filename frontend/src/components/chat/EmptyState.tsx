// New chat: app name, tagline, the four books, and example questions that send on click.
import { motion, type Variants } from "motion/react";
import { ArrowUpRight } from "lucide-react";
import { AndromedaMark } from "@/components/AndromedaMark";
import { APP_NAME, TAGLINE } from "@/components/AppLogo";
import { BOOK_ORDER, BOOK_STYLES } from "@/lib/books";
import { cn } from "@/lib/utils";

export const EXAMPLE_QUESTIONS = [
  "What is the incubation period of measles?",
  "What are the causes of epistaxis?",
  "How is a ligature mark in hanging different from strangulation?",
  "What is the treatment of trachoma?",
];

const ease = [0.22, 1, 0.36, 1] as const;
const container: Variants = { hidden: {}, show: { transition: { staggerChildren: 0.06, delayChildren: 0.05 } } };
const item: Variants = {
  hidden: { opacity: 0, y: 10 },
  show: { opacity: 1, y: 0, transition: { duration: 0.5, ease } },
};

export function EmptyState({ onAsk, disabled = false }: { onAsk: (question: string) => void; disabled?: boolean }) {
  return (
    <motion.div
      variants={container}
      initial="hidden"
      animate="show"
      className="@container max-w-chat mx-auto flex flex-col items-center px-4 pt-10 pb-6 text-center sm:pt-[12vh]"
    >
      <motion.div variants={item}>
        <AndromedaMark animated className="size-24 drop-shadow-[0_3px_8px_rgb(0_154_218/0.22)]" />
      </motion.div>
      <motion.h1 variants={item} className="font-display mt-5 text-[2.15rem] leading-[1.1] font-semibold sm:text-[2.75rem]">
        {APP_NAME}
      </motion.h1>
      <motion.p variants={item} className="text-muted-foreground mt-3 text-base">
        {TAGLINE}
      </motion.p>

      <motion.ul variants={container} className="mt-10 grid w-full gap-3 @xl:grid-cols-2" aria-label="The four textbooks">
        {BOOK_ORDER.map((b) => {
          const s = BOOK_STYLES[b];
          return (
            <motion.li
              key={b}
              variants={item}
              whileHover={{ y: -2 }}
              transition={{ type: "spring", stiffness: 400, damping: 30 }}
              className="bg-card shadow-card hover:border-foreground/15 relative overflow-hidden rounded-xl border px-4 py-3.5 text-left transition-[border-color,box-shadow] duration-200 hover:shadow-md"
            >
              <span aria-hidden className={cn("absolute inset-y-0 left-0 w-1", s.solid)} />
              <p className={cn("pl-1.5 font-medium", s.text)}>{s.title}</p>
              <p className="text-muted-foreground pl-1.5 text-sm">{s.subject}</p>
            </motion.li>
          );
        })}
      </motion.ul>

      <motion.h2 variants={item} className="text-muted-foreground mt-10 mb-3 text-xs font-medium tracking-wide uppercase">
        Try asking
      </motion.h2>
      <motion.div variants={container} className="grid w-full gap-2 @xl:grid-cols-2">
        {EXAMPLE_QUESTIONS.map((q) => (
          <motion.button
            key={q}
            variants={item}
            type="button"
            disabled={disabled}
            onClick={() => onAsk(q)}
            whileTap={{ scale: 0.98 }}
            className={cn(
              "group bg-card flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-left text-sm transition-[background-color,border-color,box-shadow] duration-200",
              "hover:border-primary/35 hover:bg-accent/50 hover:shadow-sm",
              "focus-visible:ring-ring/50 outline-none focus-visible:ring-[3px] disabled:pointer-events-none disabled:opacity-50",
            )}
          >
            <span>{q}</span>
            <ArrowUpRight className="text-muted-foreground group-hover:text-primary mt-0.5 size-4 shrink-0 transition-[transform,color] duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
          </motion.button>
        ))}
      </motion.div>
    </motion.div>
  );
}
