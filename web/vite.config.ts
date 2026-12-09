import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import checker from "vite-plugin-checker";

// https://vite.dev/config/
export default defineConfig(({ command }) => ({
  plugins: [
    react(),
    // Type errors show in the dev overlay; type and lint errors fail `vite build`. Lint stays out
    // of the dev overlay: the checker re-lints changed files against stale type info and reports
    // false "error typed" failures (`pnpm lint` / `eslint .` is the real check).
    checker({
      typescript: { buildMode: true },
      eslint: command === "build" && { lintCommand: "eslint . --max-warnings 0", useFlatConfig: true },
    }),
  ],
}));
