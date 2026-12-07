<script setup lang="ts">
import { thumbUrl } from '../api/client'
import type { SortGroup } from '../api/types'
import EmptyState from './EmptyState.vue'

const props = defineProps<{
  groups: SortGroup[]
  currentId: number | null
  selectedCount: number
  busy: boolean
}>()

const emit = defineEmits<{ (e: 'activate', id: number): void }>()

function codeOf(group: SortGroup): string {
  return group.name || `#${group.id}`
}

function activate(group: SortGroup): void {
  if (props.busy) return
  emit('activate', group.id)
}
</script>

<template>
  <nav class="rail" aria-label="目标组">
    <header class="rail-head">
      <span>目标组</span>
      <span class="mono muted">{{ groups.length }}</span>
    </header>

    <p v-if="selectedCount > 0" class="rail-hint">
      已选 <span class="mono">{{ selectedCount }}</span> 张，点击组即移入
    </p>
    <p v-else class="rail-hint muted">单击组设为当前目标组</p>

    <ul v-if="groups.length > 0" class="rail-list scroll-area">
      <li v-for="group in groups" :key="group.id">
        <button
          class="rail-row"
          :class="{ 'rail-row--active': group.id === currentId }"
          type="button"
          :disabled="busy"
          :title="`${codeOf(group)}，成员 ${group.members} 张`"
          @click="activate(group)"
        >
          <span class="rail-thumb">
            <img
              v-if="group.preview"
              class="rail-thumb-img"
              :src="thumbUrl(group.preview)"
              :alt="codeOf(group)"
              width="24"
              height="24"
              loading="lazy"
              decoding="async"
            />
            <span v-else class="rail-thumb-empty">无图</span>
          </span>
          <span class="rail-code mono">{{ codeOf(group) }}</span>
          <span class="rail-members mono" :title="`成员 ${group.members} 张`">{{ group.members }}</span>
        </button>
      </li>
    </ul>

    <div v-else class="rail-empty">
      <EmptyState message="暂无已核查的组" hint="在工作台把组标记核查后，才会出现在这里" />
    </div>
  </nav>
</template>

<style scoped>
.rail {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
  height: 100%;
  min-height: 0;
  padding: var(--space-1) 0;
  background: var(--color-surface);
}

.rail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: var(--row-height);
  padding: 0 var(--space-2);
  font-weight: 600;
}

.rail-hint {
  padding: 0 var(--space-2) var(--space-1);
  color: var(--color-text-muted);
}

.rail-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 0 var(--space-1) var(--space-1);
}

.rail-row {
  display: flex;
  align-items: center;
  gap: var(--space-1);
  width: 100%;
  height: var(--row-height);
  padding: 0 var(--space-1);
  border: var(--border-width) solid transparent;
  border-radius: var(--radius);
  background: transparent;
  text-align: left;
  transition: var(--transition-hover);
}

.rail-row:hover:not(:disabled) {
  background: var(--color-surface-hover);
}

.rail-row--active {
  border-color: var(--color-accent-border);
  background: var(--color-accent-bg);
}

.rail-thumb {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  overflow: hidden;
  border-radius: var(--radius);
  background: var(--color-surface-sunken);
  flex: none;
}

.rail-thumb-img {
  display: block;
  width: 24px;
  height: 24px;
  object-fit: cover;
}

.rail-thumb-empty {
  color: var(--color-text-muted);
  font-size: var(--font-size);
  line-height: var(--line-height);
}

.rail-code {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.rail-members {
  color: var(--color-text-muted);
}

.rail-row--active .rail-members {
  color: var(--color-accent-text);
}

.rail-empty {
  padding: 0 var(--space-2) var(--space-2);
}
</style>
