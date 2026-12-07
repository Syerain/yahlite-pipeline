import { createRouter, createWebHistory } from 'vue-router'
import SortView from './views/SortView.vue'
import WorkbenchView from './views/WorkbenchView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/', redirect: '/workbench' },
    { path: '/workbench', name: 'workbench', component: WorkbenchView },
    { path: '/sort', name: 'sort', component: SortView },
    // SPA 回退：后端把未知路径交给前端，这里再收敛到工作台
    { path: '/:pathMatch(.*)*', redirect: '/workbench' },
  ],
})

export default router
