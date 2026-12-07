import { computed, ref } from 'vue'
import { fetchPhotos } from '../api/client'
import type { Photo, Pool } from '../api/types'

export const PAGE_SIZE = 80

// 当前池、当前页与照片明细；每页固定 80 张由后端决定
export function usePhotoPool() {
  const pool = ref<Pool>('noise')
  const page = ref(0)
  const photos = ref<Photo[]>([])
  const total = ref(0)
  const loading = ref(false)
  const totalPages = computed(() => Math.max(1, Math.ceil(total.value / PAGE_SIZE)))

  async function reload(): Promise<void> {
    loading.value = true
    try {
      const result = await fetchPhotos(pool.value, page.value)
      const lastPage = Math.max(0, Math.ceil(result.total / PAGE_SIZE) - 1)
      // 移动照片后当前页可能越界，退到新的末页再取一次
      if (result.photos.length === 0 && page.value > lastPage) {
        page.value = lastPage
        await reload()
        return
      }
      photos.value = result.photos
      total.value = result.total
      page.value = result.page
    } finally {
      loading.value = false
    }
  }

  async function setPool(next: Pool): Promise<void> {
    const previousPool = pool.value
    const previousPage = page.value
    pool.value = next
    page.value = 0
    try {
      await reload()
    } catch (error) {
      // 取数失败时退回原池，避免标题与网格不一致
      pool.value = previousPool
      page.value = previousPage
      throw error
    }
  }

  async function setPage(next: number): Promise<void> {
    const target = Math.min(Math.max(0, next), totalPages.value - 1)
    if (target === page.value) return
    const previous = page.value
    page.value = target
    try {
      await reload()
    } catch (error) {
      page.value = previous
      throw error
    }
  }

  return { pool, page, photos, total, loading, totalPages, reload, setPool, setPage }
}
