import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "../latentlab/web", emptyOutDir: true, chunkSizeWarningLimit: 2000 },
  // Keep the original browser Host aligned with Origin for the local API.
  server: { proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: false } } },
});
