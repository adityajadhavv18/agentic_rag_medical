/**
 * Mock mode content: books, canned answers and clarify cards.
 * Citation pages are real (taken from the chunk file), so the PDF panel opens the right page of the real book.
 * The answer texts are short study-style summaries for testing the UI, not output of the real agent.
 */
import type { Book, BookInfo, Citation, ClarifyQuestion, Quote, WebSearch } from "../types";

export const BOOK_TITLES: Record<Book, string> = {
  park_psm: "Park's Preventive and Social Medicine",
  khurana_ophthal: "Khurana Ophthalmology",
  dhingra_ent: "Dhingra ENT",
  bardale_fmt: "Bardale Forensic Medicine",
};

export const MOCK_BOOKS: BookInfo[] = [
  { book: "park_psm", book_title: BOOK_TITLES.park_psm, pages: 1073, pdf_url: "/books/park_psm/pdf" },
  { book: "khurana_ophthal", book_title: BOOK_TITLES.khurana_ophthal, pages: 668, pdf_url: "/books/khurana_ophthal/pdf" },
  { book: "dhingra_ent", book_title: BOOK_TITLES.dhingra_ent, pages: 556, pdf_url: "/books/dhingra_ent/pdf" },
  { book: "bardale_fmt", book_title: BOOK_TITLES.bardale_fmt, pages: 583, pdf_url: "/books/bardale_fmt/pdf" },
];

type Cite = Omit<Citation, "n" | "book_title">;

function cite(c: Cite): Omit<Citation, "n"> {
  return { ...c, book_title: BOOK_TITLES[c.book] };
}

const C = {
  measles1: cite({ book: "park_psm", chapter: "Epidemiology of Communicable Diseases", section: "Measles (Rubeola) › Epidemiological determinants", pages: "p. 165", pdf_page: 177, pdf_page_end: 177 }),
  measles2: cite({ book: "park_psm", chapter: "Epidemiology of Communicable Diseases", section: "Measles (Rubeola)", pages: "pp. 165-166", pdf_page: 177, pdf_page_end: 178 }),
  epistaxis1: cite({ book: "dhingra_ent", chapter: "Epistaxis", section: null, pages: "p. 197", pdf_page: 212, pdf_page_end: 212 }),
  epistaxis2: cite({ book: "dhingra_ent", chapter: "Epistaxis", section: "External carotid system", pages: "pp. 197-198", pdf_page: 212, pdf_page_end: 213 }),
  hanging: cite({ book: "bardale_fmt", chapter: "Violent Asphyxia", section: "Hanging › Types", pages: "pp. 288-289", pdf_page: 307, pdf_page_end: 308 }),
  strangulation: cite({ book: "bardale_fmt", chapter: "Violent Asphyxia", section: "Strangulation", pages: "p. 296", pdf_page: 315, pdf_page_end: 315 }),
  trachoma1: cite({ book: "khurana_ophthal", chapter: "Diseases of Conjunctiva", section: "Chronic bacterial conjunctivitis › Grading of trachoma", pages: "p. 72", pdf_page: 78, pdf_page_end: 78 }),
  trachoma2: cite({ book: "khurana_ophthal", chapter: "Diseases of Conjunctiva", section: "Chronic bacterial conjunctivitis › Trachoma", pages: "pp. 72-73", pdf_page: 78, pdf_page_end: 79 }),
  vitaminA: cite({ book: "park_psm", chapter: "Nutrition and Health", section: "Vitamin A", pages: "p. 744", pdf_page: 756, pdf_page_end: 756 }),
  xeroPark: cite({ book: "park_psm", chapter: "Nutrition and Health", section: "Nutritional problems in public health › Xerophthalmia", pages: "p. 772", pdf_page: 784, pdf_page_end: 784 }),
  xerosis: cite({ book: "khurana_ophthal", chapter: "Diseases of Conjunctiva", section: "Xerosis of conjunctiva", pages: "p. 93", pdf_page: 99, pdf_page_end: 99 }),
  poag: cite({ book: "khurana_ophthal", chapter: "Glaucoma", section: "Primary open-angle glaucoma", pages: "p. 236", pdf_page: 242, pdf_page_end: 242 }),
  csom: cite({ book: "dhingra_ent", chapter: "Cholesteatoma and Chronic Otitis Media", section: "Types of CSOM", pages: "p. 75", pdf_page: 90, pdf_page_end: 90 }),
};

export interface AnswerScript {
  /** Short topic name, used to rewrite follow-ups ("What about complications?" -> "... of measles?"). */
  topic: string;
  text: string;
  citations: Omit<Citation, "n">[];
}

/** Which canned answer a question gets (first match wins). Anything else -> "I don't know". */
export const ANSWERS: { match: RegExp; script: AnswerScript }[] = [
  {
    match: /complications?.*measles|measles.*complications?/,
    script: {
      topic: "measles",
      text:
        "Common **complications of measles** are **diarrhoea**, **pneumonia** and **otitis media** [1]. " +
        "Less often it leads to **encephalitis**, and years later, rarely, **subacute sclerosing panencephalitis (SSPE)** [1].\n\n" +
        "Measles also worsens **malnutrition** and can precipitate **vitamin A deficiency** in children [1].",
      citations: [C.measles2],
    },
  },
  {
    match: /measles|rubeola/,
    script: {
      topic: "measles",
      text:
        "The **incubation period of measles** is about **10 days** from exposure to the onset of fever, " +
        "and about **14 days** to the appearance of the rash [1].\n\n" +
        "- Measles is infectious from about **4 days before to 5 days after** the rash appears [1].\n" +
        "- Infectivity is highest during the **prodromal (catarrhal) stage** [2].\n" +
        "- Live vaccine given within **3 days of exposure** may prevent the disease [2].",
      citations: [C.measles1, C.measles2],
    },
  },
  {
    match: /epistaxis|nose ?bleed|nasal bleed/,
    script: {
      topic: "epistaxis",
      text:
        "Causes of epistaxis are grouped as **local** and **general** [1][2].\n\n" +
        "**Local causes**\n" +
        "- Trauma: nose picking, injuries, fractures of the nose [2]\n" +
        "- Infections: rhinitis, sinusitis [2]\n" +
        "- Foreign bodies and neoplasms, e.g. angiofibroma [2]\n" +
        "- Deviated nasal septum and septal perforation [2]\n\n" +
        "**General causes**\n" +
        "- Hypertension [2]\n" +
        "- Blood disorders and anticoagulant drugs [2]\n\n" +
        "Most bleeds start in **Little's area** on the front of the septum [1].",
      citations: [C.epistaxis1, C.epistaxis2],
    },
  },
  {
    match: /hanging|strangulation|ligature/,
    script: {
      topic: "ligature marks",
      text:
        "**Hanging** [1]\n" +
        "- Mark runs **obliquely**, usually **above the thyroid cartilage**\n" +
        "- **Incomplete**: there is a gap at the site of the knot\n" +
        "- Base is pale, hard and **parchment-like**\n\n" +
        "**Strangulation** [2]\n" +
        "- Mark runs **horizontally**, usually **at or below the thyroid cartilage**\n" +
        "- **Complete**: it encircles the neck evenly\n" +
        "- Bruises and abrasions around the mark are common [2]",
      citations: [C.hanging, C.strangulation],
    },
  },
  {
    match: /trachoma|eye discharge|conjunctivitis/,
    script: {
      topic: "trachoma",
      text:
        "Treatment of trachoma follows the WHO **SAFE** strategy [2]:\n\n" +
        "- **S**urgery for trichiasis and entropion\n" +
        "- **A**ntibiotics: topical **tetracycline 1%** ointment for 6 weeks, or a **single oral dose of azithromycin** [1][2]\n" +
        "- **F**acial cleanliness\n" +
        "- **E**nvironmental improvement [2]",
      citations: [C.trachoma1, C.trachoma2],
    },
  },
  {
    // The two-book answer: Park (public health) + Khurana (eye).
    match: /vitamin a|xerophthalmia|night blindness|bitot/,
    script: {
      topic: "vitamin A deficiency",
      text:
        "Vitamin A deficiency causes **xerophthalmia**, a range of eye signs [2][3]:\n\n" +
        "- **Night blindness** is the earliest symptom [2]\n" +
        "- **Conjunctival xerosis** and **Bitot's spots** [3]\n" +
        "- **Corneal xerosis**, ulceration and **keratomalacia** when deficiency is severe [2]\n\n" +
        "For prevention, India gives **1 lakh IU** of vitamin A at 9 months, then **2 lakh IU every 6 months** " +
        "up to 5 years of age [1].",
      citations: [C.vitaminA, C.xeroPark, C.xerosis],
    },
  },
  {
    match: /glaucoma/,
    script: {
      topic: "glaucoma",
      text:
        "**Primary open-angle glaucoma** is a slowly progressive optic neuropathy with an **open angle** [1]. " +
        "Typical findings are raised intraocular pressure, **cupping of the optic disc** and **visual field defects** [1].\n\n" +
        "Treatment usually starts with eye drops that lower the pressure [1].",
      citations: [C.poag],
    },
  },
  {
    match: /csom|otitis media|ear discharge/,
    script: {
      topic: "CSOM",
      text:
        "**Chronic suppurative otitis media (CSOM)** is of two types [1]:\n\n" +
        "- **Tubotympanic (safe)**: central perforation, profuse mucoid discharge\n" +
        "- **Atticoantral (unsafe)**: attic or marginal perforation, scanty foul-smelling discharge, " +
        "often with **cholesteatoma** [1]",
      citations: [C.csom],
    },
  },
];

export const GREETING_TEXT =
  "Hi! I'm Andromeda, your MBBS study assistant. I answer from four textbooks: Park's PSM, Khurana Ophthalmology, " +
  "Dhingra ENT and Bardale Forensic Medicine. What would you like to ask?";
export const REFUSAL_TEXT =
  "Sorry, I can only answer questions from Park's PSM, Khurana Ophthalmology, Dhingra ENT and Bardale Forensic " +
  "Medicine. This question is outside those books.";
export const IDK_TEXT =
  "I don't know based on the four textbooks. I couldn't find this in Park's PSM, Khurana, Dhingra or Bardale.";
export const ERROR_TEXT = "Something went wrong while answering. Please try again.";
export const CLARIFY_FIRST =
  "Please answer the clarification questions above first. To ask something different, start a new chat.";
export const WEB_UNAVAILABLE = "Web search is unavailable right now. Please try again later.";

export const GREETING_RE = /^(hi+|hello|hey|good (morning|afternoon|evening)|thanks|thank you|bye)\b/;
export const REFUSAL_RE = /\b(cricket|ipl|football|movie|film|song|stock|bitcoin|weather|recipe|python)\b/;
export const FOLLOW_UP_RE = /^(and|what about|how about|also)\b/;

/** Vague one-word "discharge": where from, and what about it. */
export const DISCHARGE_QUESTIONS: ClarifyQuestion[] = [
  { id: 1, question: "Where is the discharge from?", options: ["Ear", "Nose", "Eye", "Other"] },
  { id: 2, question: "What would you like to know?", options: ["Causes", "Types", "Treatment", "Other"] },
];

/** Any other very short message: which subject. */
export const SUBJECT_QUESTIONS: ClarifyQuestion[] = [
  {
    id: 1,
    question: "Which subject is your question about?",
    options: ["Community medicine (Park)", "Eye (Khurana)", "ENT (Dhingra)", "Forensic medicine (Bardale)", "Other"],
  },
];

export const QUOTES: Quote[] = [
  { quote: "Wherever the art of medicine is loved, there is also a love of humanity.", author: "Hippocrates" },
  { quote: "The good physician treats the disease; the great physician treats the patient who has the disease.", author: "William Osler" },
  { quote: "Observe, record, tabulate, communicate.", author: "William Osler" },
];

/** Links are real site searches for the query; snippets say they're mock. */
export function mockWebSearch(query: string): WebSearch {
  const q = encodeURIComponent(query);
  const note = "Mock result: in the live app this is the page's own summary.";
  return {
    query,
    searched_at: new Date().toISOString(),
    results: [
      { title: `${query} | World Health Organization`, url: `https://www.who.int/home/search-results?indexCatalogue=genericsearchindex1&searchQuery=${q}`, site: "who.int", snippet: note },
      { title: `${query} | PubMed`, url: `https://pubmed.ncbi.nlm.nih.gov/?term=${q}`, site: "pubmed.ncbi.nlm.nih.gov", snippet: note },
      { title: `${query} | NCBI Bookshelf`, url: `https://www.ncbi.nlm.nih.gov/books/?term=${q}`, site: "ncbi.nlm.nih.gov", snippet: note },
      { title: `${query} | CDC`, url: `https://search.cdc.gov/search/?query=${q}`, site: "cdc.gov", snippet: note },
      { title: `${query} | MedlinePlus`, url: `https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta?v%3Aproject=medlineplus&query=${q}`, site: "medlineplus.gov", snippet: note },
    ],
  };
}
