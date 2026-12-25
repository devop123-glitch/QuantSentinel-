import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// The browser talks to /api on the same origin. The dev server forwards those calls to the
// FastAPI backend and adds the X-API-Key header here, on the server side, so the key is never
// part of the JavaScript bundle. (In Docker, nginx does the same job.)
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, "..", "");
  const target = env.VITE_API_TARGET || `http://localhost:${env.API_HOST_PORT || "8000"}`;
  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ""),
          headers: { "X-API-Key": env.API_KEY || "change-me" },
        },
      },
    },
  };
});
