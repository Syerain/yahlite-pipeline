import { computed, ref } from 'vue'

// 选择集与 Shift 区间的锚点都留在当前页内，换池换页时由调用方清空
export function useSelection() {
  const selected = ref<Set<string>>(new Set())
  const anchor = ref<number | null>(null)

  const count = computed(() => selected.value.size)

  function isSelected(uid: string): boolean {
    return selected.value.has(uid)
  }

  function uids(): string[] {
    return [...selected.value]
  }

  function clear(): void {
    selected.value = new Set()
    anchor.value = null
  }

  function click(uid: string, index: number, ordered: string[], event: MouseEvent): void {
    const next = new Set(selected.value)

    if (event.shiftKey && anchor.value !== null) {
      const start = Math.min(anchor.value, index)
      const end = Math.max(anchor.value, index)
      for (let i = start; i <= end; i += 1) {
        const item = ordered[i]
        if (item !== undefined) next.add(item)
      }
      selected.value = next
      return
    }

    if (event.ctrlKey || event.metaKey) {
      if (next.has(uid)) next.delete(uid)
      else next.add(uid)
      selected.value = next
      anchor.value = index
      return
    }

    selected.value = new Set([uid])
    anchor.value = index
  }

  return { selected, count, isSelected, uids, clear, click }
}
