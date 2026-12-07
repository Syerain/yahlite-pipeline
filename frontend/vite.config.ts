import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 后端默认监听本机 8766（8765 已被 semi-paperless-note 长期占用），开发期由 Vite 代理三条同源路径
const backend = 'http://127.0.0.1:8766'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: backend },
      '/thumbs': { target: backend },
      '/image': { target: backend },
    },
  },
})
