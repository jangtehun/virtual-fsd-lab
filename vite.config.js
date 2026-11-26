import { defineConfig } from 'vite';
// base './': 빌드 결과(dist)를 어느 경로에 올려도 동작 (GitHub Pages 하위 경로 /<저장소>/ · Vercel 루트 모두)
export default defineConfig({
  base: './',
  server: { port: 5173, host: true },
  build: { chunkSizeWarningLimit: 4000 },
});
