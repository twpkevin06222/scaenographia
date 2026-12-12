// Display units for lengths and areas. The scene is always metres; only labels and inputs convert.
import { create } from "zustand";

export type Units = "metric" | "imperial";

const INCH = 0.0254;
const FOOT = 0.3048;

/** "3.25 m", or feet and inches to the nearest half inch: "10′ 8½″". */
export function formatLength(m: number, units: Units): string {
  if (units === "metric") return `${m.toFixed(2)} m`;
  const halves = Math.round((Math.abs(m) / INCH) * 2);
  const [ft, inch] = [Math.floor(halves / 24), (halves % 24) / 2];
  return `${m < 0 ? "−" : ""}${ft ? `${ft}′ ` : ""}${Math.floor(inch)}${inch % 1 ? "½" : ""}″`;
}

export const formatArea = (m2: number, units: Units) =>
  units === "metric" ? `${m2.toFixed(1)} m²` : `${Math.round(m2 / FOOT ** 2)} ft²`;

/** The unit typed into number fields: metres, or inches (`per` metres each). */
export const inputUnit = (units: Units) =>
  units === "metric" ? { label: "m", per: 1, step: 0.01 } : { label: "in", per: INCH, step: 0.5 };

const KEY = "scaenographia:units";
const stored = typeof localStorage === "undefined" ? null : localStorage.getItem(KEY);

/** This browser's choice, shared by every view. */
export const useUnits = create<{ units: Units; setUnits: (units: Units) => void }>((set) => ({
  units: stored === "imperial" ? "imperial" : "metric",
  setUnits: (units) => {
    localStorage.setItem(KEY, units);
    set({ units });
  },
}));
