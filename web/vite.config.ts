import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import checker from "vite-plugin-checker";

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    // Type and lint errors show in the dev overlay and fail `vite build`.
    checker({
      typescript: { buildMode: true },
      eslint: { lintCommand: "eslint . --max-warnings 0", useFlatConfig: true },
    }),
  ],
});
