import { ref } from 'vue'
import {
  createGroup,
  deleteGroup,
  fetchState,
  renameGroup,
  setGroupReviewed,
  splitGroup,
} from '../api/client'
import type { Group, SplitResponse, Stats } from '../api/types'

const emptyStats: Stats = {
  photos: 0,
  grouped: 0,
  noise: 0,
  solo: 0,
  nonperson: 0,
  reviewed: 0,
}

// 组列表与各池统计的唯一持有者；写操作成功后按需重载，避免前端推算统计
export function useGroups() {
  const groups = ref<Group[]>([])
  const stats = ref<Stats>({ ...emptyStats })
  const loading = ref(false)

  async function reload(): Promise<void> {
    loading.value = true
    try {
      const state = await fetchState()
      groups.value = state.groups
      stats.value = state.stats
    } finally {
      loading.value = false
    }
  }

  function find(id: number): Group | undefined {
    return groups.value.find((item) => item.id === id)
  }

  async function rename(id: number, name: string): Promise<void> {
    await renameGroup(id, name)
    const target = find(id)
    if (target) target.name = name
  }

  async function review(id: number, reviewed: boolean): Promise<void> {
    await setGroupReviewed(id, reviewed)
    const target = find(id)
    if (target) target.reviewed = reviewed
    stats.value = {
      ...stats.value,
      reviewed: Math.max(0, stats.value.reviewed + (reviewed ? 1 : -1)),
    }
  }

  async function remove(id: number): Promise<void> {
    await deleteGroup(id)
    await reload()
  }

  async function create(): Promise<{ id: number; name: string }> {
    const created = await createGroup()
    await reload()
    return { id: created.id, name: created.name }
  }

  async function split(gid: number, sim: number): Promise<SplitResponse> {
    const result = await splitGroup(gid, sim)
    if (result.ok) await reload()
    return result
  }

  return { groups, stats, loading, reload, find, rename, review, remove, create, split }
}
