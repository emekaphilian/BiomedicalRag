import { defineConfig } from "vitest/config";
import { loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  if (mode === "production") {
    const { VITE_API_URL } = loadEnv(mode, ".", "");
    if (!VITE_API_URL?.trim()) {
      throw new Error(
        "Production builds require VITE_API_URL to point to the public FastAPI origin.",
      );
    }

    let apiUrl: URL;
    try {
      apiUrl = new URL(VITE_API_URL);
    } catch {
      throw new Error("VITE_API_URL must be an absolute HTTPS origin.");
    }
    if (
      apiUrl.protocol !== "https:" ||
      apiUrl.pathname !== "/" ||
      apiUrl.search ||
      apiUrl.hash ||
      ["localhost", "127.0.0.1", "::1"].includes(apiUrl.hostname) ||
      apiUrl.hostname.endsWith(".example.com") ||
      apiUrl.hostname.endsWith(".example.net") ||
      apiUrl.hostname.endsWith(".invalid")
    ) {
      throw new Error(
        "VITE_API_URL must be a public HTTPS origin without a path, query, or fragment.",
      );
    }
  }

  return {
    plugins: [react()],
    test: {
      environment: "jsdom",
      setupFiles: ["./src/testSetup.ts"],
      css: true,
    },
  };
});
