/**
 * How each book looks in the UI. Class names are written out in full so Tailwind can see them.
 * Colours come from the theme tokens in index.css (Park green, Khurana indigo, Dhingra amber, Bardale rose).
 */
import type { Book } from "@/types";

export interface BookStyle {
  /** Short name for chips: "Park's PSM". */
  short: string;
  title: string;
  subject: string;
  /** Chip: soft background + readable text + faint border. */
  chip: string;
  /** Solid colour: dots, bars, left borders. */
  solid: string;
  /** Text in the strong book colour (headings on cards). */
  text: string;
  border: string;
}

export const BOOK_STYLES: Record<Book, BookStyle> = {
  park_psm: {
    short: "Park's PSM",
    title: "Park's Preventive and Social Medicine",
    subject: "Community medicine",
    chip: "bg-park-soft text-park-fg border-park/30",
    solid: "bg-park",
    text: "text-park-fg",
    border: "border-park",
  },
  khurana_ophthal: {
    short: "Khurana",
    title: "Khurana Ophthalmology",
    subject: "Eye",
    chip: "bg-khurana-soft text-khurana-fg border-khurana/30",
    solid: "bg-khurana",
    text: "text-khurana-fg",
    border: "border-khurana",
  },
  dhingra_ent: {
    short: "Dhingra",
    title: "Dhingra ENT",
    subject: "Ear, nose and throat",
    chip: "bg-dhingra-soft text-dhingra-fg border-dhingra/40",
    solid: "bg-dhingra",
    text: "text-dhingra-fg",
    border: "border-dhingra",
  },
  bardale_fmt: {
    short: "Bardale",
    title: "Bardale Forensic Medicine",
    subject: "Forensic medicine",
    chip: "bg-bardale-soft text-bardale-fg border-bardale/30",
    solid: "bg-bardale",
    text: "text-bardale-fg",
    border: "border-bardale",
  },
};

export const BOOK_ORDER: Book[] = ["park_psm", "khurana_ophthal", "dhingra_ent", "bardale_fmt"];
