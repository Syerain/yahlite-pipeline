<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Tag } from '../api/types'

const props = defineProps<{
  tags: Tag[]
  selectedId: number | null
  loading: boolean
}>()

const emit = defineEmits<{
  (e: 'select', tag: Tag): void
}>()

// 契约规定 grp 只取这四种，顺序即面板内的分组顺序
const GROUP_ORDER = ['内容', '风格', '构图', '主观'] as const

const PANEL_KEY = 'yahlite.tagPanel.open'

function readFlag(key: string, fallback: boolean): boolean {
  try {
    const raw = localStorage.getItem(key)
    return raw === null ? fallback : raw === '1'
  } catch {
    // 隐私模式下 localStorage 可能抛错，退回默认展开
    return fallback
  }
}

const panelOpen = ref(readFlag(PANEL_KEY, true))

function togglePanel(): void {
  panelOpen.value = !panelOpen.value
  try {
    localStorage.setItem(PANEL_KEY, panelOpen.value ? '1' : '0')
  } catch {
    // 写入失败只影响记忆，本次折叠仍然生效
  }
}

const collapsedGroups = ref<Record<string, boolean>>({})

function toggleGroup(key: string): void {
  collapsedGroups.value = { ...collapsedGroups.value, [key]: !collapsedGroups.value[key] }
}

type TagGroup = { key: string; tags: Tag[]; hits: number }

const groups = computed<TagGroup[]>(() => {
  const buckets = new Map<string, Tag[]>()
  for (const key of GROUP_ORDER) buckets.set(key, [])
  for (const tag of props.tags) {
    const bucket = buckets.get(tag.grp)
    if (bucket) bucket.push(tag)
    else buckets.set(tag.grp, [tag]) // 未知分组追加到末尾，不静默丢弃标签
  }
  return [...buckets.entries()]
    .filter(([, items]) => items.length > 0)
    .map(([key, items]) => ({
      key,
      // 组内按命中数降序，命中相同时按 id 升序保证顺序稳定
      tags: [...items].sort((a, b) => b.hits - a.hits || a.id - b.id),
      hits: items.reduce((sum, tag) => sum + tag.hits, 0),
    }))
})

function titleOf(tag: Tag): string {
  return tag.experimental ? `${tag.label}：实验性标签，仅作候选生成` : tag.label
}
</script>

<template>
  <section class="tag-panel" aria-label="标签导航">
    <header class="tag-head">
      <span class="tag-title">标签</span>
      <span v-if="loading" class="muted">更新中</span>
      <span class="spacer"></span>
      <button
        class="switch"
        type="button"
        role="switch"
        :aria-checked="panelOpen"
        :aria-label="panelOpen ? '折叠标签面板' : '展开标签面板'"
        :title="panelOpen ? '折叠标签面板' : '展开标签面板'"
        @click="togglePanel"
      >
        <span class="switch-knob" :class="{ 'switch-knob--on': panelOpen }"></span>
      </button>
    </header>

    <div v-if="panelOpen" class="tag-body scroll-area">
      <p v-if="tags.length === 0" class="tag-empty muted">暂无标签</p>

      <section v-for="group in groups" :key="group.key" class="tag-group">
        <button
          class="tag-group-head"
          type="button"
          :aria-expanded="!collapsedGroups[group.key]"
          @click="toggleGroup(group.key)"
        >
          <span class="tag-group-name">{{ group.key }}</span>
          <span class="spacer"></span>
          <span class="tag-group-meta muted">
            {{ group.tags.length }} 项 · <span class="mono">{{ group.hits }}</span> 命中
          </span>
        </button>

        <ul v-if="!collapsedGroups[group.key]">
          <li v-for="tag in group.tags" :key="tag.id">
            <button
              class="tag-row"
              :class="{
                'tag-row--active': selectedId === tag.id,
                'tag-row--experimental': tag.experimental,
              }"
              type="button"
              :aria-pressed="selectedId === tag.id"
              :title="titleOf(tag)"
              @click="emit('select', tag)"
            >
              <span class="tag-label">{{ tag.label }}</span>
              <span class="spacer"></span>
              <span class="tag-hits mono">{{ tag.hits }}</span>
            </button>
          </li>
        </ul>
      </section>
    </div>
  </section>
</template>

<style scoped>
.tag-panel {
  display: flex;
  flex: 0 0 auto;
  flex-direction: column;
  min-height: 0;
  /* 面板高度封顶，短视口下也让出空间给上方的池与组列表 */
  max-height: min(320px, 42vh);
  border-top: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.tag-head {
  display: flex;
  flex: 0 0 auto;
  align-items: center;
  gap: var(--space-2);
  height: var(--row-height);
  padding: 0 var(--space-2);
}

.tag-title {
  font-weight: 600;
}

.tag-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 0 var(--space-1) var(--space-2);
}

.tag-empty {
  padding: var(--space-2);
}

.tag-group-head {
  display: flex;
  align-items: center;
  gap: var(--space-1);
  width: 100%;
  height: var(--row-height);
  padding: 0 var(--space-1);
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  text-align: left;
  transition: var(--transition-hover);
}

.tag-group-head:hover {
  background: var(--color-surface-hover);
}

.tag-group-name {
  color: var(--color-text-muted);
}

.tag-group-meta {
  font-size: var(--font-size);
}

.tag-row {
  display: flex;
  align-items: center;
  gap: var(--space-1);
  width: 100%;
  height: var(--row-height);
  padding: 0 var(--space-1) 0 var(--space-2);
  border: var(--border-width) solid transparent;
  border-radius: var(--radius);
  background: transparent;
  text-align: left;
  transition: var(--transition-hover);
}

.tag-row:hover {
  background: var(--color-surface-hover);
}

.tag-row--active {
  border-color: var(--color-accent-border);
  background: var(--color-accent-bg);
}

.tag-row--active .tag-label {
  color: var(--color-accent-text);
}

/* 实验性标签：左侧虚线边加弱化文字，选中时虚线边仍然保留 */
.tag-row--experimental {
  border-left-style: dashed;
  border-left-color: var(--color-warning-border);
}

.tag-row--experimental .tag-label {
  color: var(--color-text-muted);
}

.tag-label {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.tag-hits {
  min-width: 32px;
  color: var(--color-text-muted);
  text-align: right;
}

.switch {
  position: relative;
  width: 28px;
  height: 16px;
  padding: 0;
  border: var(--border-width) solid var(--color-border-strong);
  border-radius: 8px;
  background: var(--color-surface-sunken);
}

.switch-knob {
  position: absolute;
  top: 1px;
  left: 1px;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--color-border-strong);
}

.switch-knob--on {
  left: 13px;
  background: var(--color-accent);
}
</style>
