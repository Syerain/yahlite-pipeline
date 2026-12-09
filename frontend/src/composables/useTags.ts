import { computed, ref } from 'vue'
import { fetchTagPhotos, fetchTags } from '../api/client'
import type { Tag, TagPhoto, TagsStats } from '../api/types'
import { PAGE_SIZE } from './usePhotoPool'

const emptyStats: TagsStats = { tags: 0, photos: 0, tagged: 0 }

// 标签列表、当前筛选标签与标签视图的分页都收在这里；池与页状态仍归 usePhotoPool，互不覆盖
export function useTags() {
  const tags = ref<Tag[]>([])
  const stats = ref<TagsStats>({ ...emptyStats })
  const loading = ref(false)

  const selected = ref<Tag | null>(null)
  const photos = ref<TagPhoto[]>([])
  const total = ref(0)
  const page = ref(0)
  const photosLoading = ref(false)
  const totalPages = computed(() => Math.max(1, Math.ceil(total.value / PAGE_SIZE)))

  function clearPhotos(): void {
    photos.value = []
    total.value = 0
    page.value = 0
  }

  // 命中数会随照片移动变化，重载后按 id 找回选中项，避免面板与主区指向不同标签
  async function reload(): Promise<void> {
    loading.value = true
    try {
      const result = await fetchTags()
      tags.value = result.tags
      stats.value = result.stats
      const current = selected.value
      if (current) {
        selected.value = result.tags.find((tag) => tag.id === current.id) ?? null
        if (selected.value === null) clearPhotos()
      }
    } finally {
      loading.value = false
    }
  }

  async function reloadPhotos(): Promise<void> {
    const current = selected.value
    if (!current) return
    photosLoading.value = true
    try {
      const result = await fetchTagPhotos(current.id, page.value)
      const lastPage = Math.max(0, Math.ceil(result.total / PAGE_SIZE) - 1)
      // 移动照片后当前页可能越界，退到新的末页再取一次
      if (result.photos.length === 0 && page.value > lastPage) {
        page.value = lastPage
        await reloadPhotos()
        return
      }
      photos.value = result.photos
      total.value = result.total
      page.value = result.page
      // 标签改名后以后端返回的文案为准
      if (selected.value) selected.value = { ...selected.value, label: result.tag.label }
    } finally {
      photosLoading.value = false
    }
  }

  async function select(tag: Tag): Promise<void> {
    if (selected.value?.id === tag.id) return
    const previousTag = selected.value
    const previousPage = page.value
    selected.value = tag
    page.value = 0
    try {
      await reloadPhotos()
    } catch (error) {
      // 取数失败时退回原标签与原页码，避免标题与网格不一致
      selected.value = previousTag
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
      await reloadPhotos()
    } catch (error) {
      page.value = previous
      throw error
    }
  }

  // 退出筛选只清标签侧状态，池与池页码保持进入前的值
  function exit(): void {
    selected.value = null
    clearPhotos()
  }

  return {
    tags,
    stats,
    loading,
    selected,
    photos,
    total,
    page,
    photosLoading,
    totalPages,
    reload,
    reloadPhotos,
    select,
    setPage,
    exit,
  }
}
