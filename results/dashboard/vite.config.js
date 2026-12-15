import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// One self-contained HTML file: opens by double-click (file://) and works on any host.
export default defineConfig({ plugins: [react(), viteSingleFile()], base: "./" });
