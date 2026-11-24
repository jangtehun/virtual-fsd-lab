// 아티팩트 배포용 빌드: JS를 app.js 한 파일로 번들
import { defineConfig } from 'vite';
export default defineConfig({
  build: {
    outDir: 'dist-artifact', emptyOutDir: true, chunkSizeWarningLimit: 5000,
    rollupOptions: {
      input: 'src/main.js',
      output: { format: 'es', entryFileNames: 'app.js', inlineDynamicImports: true },
    },
  },
});
