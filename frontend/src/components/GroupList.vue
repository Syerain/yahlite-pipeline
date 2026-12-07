<script setup lang="ts">
import { ref, watch } from 'vue'
import type { Group, Pool, Stats } from '../api/types'
import type { GroupEdit } from '../types/ui'

const props = defineProps<{
  groups: Group[]
  stats: Stats
  pool: Pool
  editing: GroupEdit | null
  busy: boolean
}>()

const emit = defineEmits<{
  (e: 'select-pool', pool: Pool): void
  (e: 'select-group', id: number): void
  (e: 'select-grouped'): void
  (e: 'open-menu', payload: { group: Group; x: number; y: number }): void
  (e: 'submit-rename', payload: { id: number; name: string }): void
  (e: 'submit-split', payload: { id: number; sim: number }): void
  (e: 'cancel-edit'): void
}>()

const fixedPools: { pool: 'noise' | 'solo' | 'nonperson'; label: string }[] = [
  { pool: 'noise', label: '噪声池' },
  { pool: 'solo', label: '独立组' },
  { pool: 'nonperson', label: '非人像池' },
]

const renameDraft = ref('')
const splitSim = ref(0.75)

const vFocus = {
  mounted(el: HTMLElement) {
    if (el instanceof HTMLInputElement) {
      el.focus()
      el.select()
    }
  },
}

watch(
  () => props.editing,
  (edit) => {
    if (!edit) return
    if (edit.mode === 'rename') {
      const group = props.groups.find((item) => item.id === edit.id)
      renameDraft.value = group ? group.name || `#${group.id}` : ''
    } else {
      splitSim.value = 0.75
    }
  },
  { immediate: true },
)

function codeOf(group: Group): string {
  return group.name || `#${group.id}`
}

function selectGroup(group: Group): void {
  if (props.busy) return
  emit('select-group', group.id)
}

function openMenuFromRow(group: Group, event: MouseEvent): void {
  event.preventDefault()
  emit('open-menu', { group, x: event.clientX, y: event.clientY })
}

function openMenuFromButton(group: Group, event: MouseEvent): void {
  event.stopPropagation()
  const rect = (event.currentTarget as HTMLElement).getBoundingClientRect()
  emit('open-menu', { group, x: rect.left, y: rect.bottom + 4 })
}

function submitRename(id: number): void {
  const name = renameDraft.value.trim()
  if (!name) return
  emit('submit-rename', { id, name })
}
</script>

<template>
  <nav class="group-list" aria-label="分组导航">
    <section class="pool-block">
      <button
        class="pool-row"
        :class="{ 'pool-row--active': typeof pool === 'number' }"
        type="button"
        @click="emit('select-grouped')"
      >
        <span class="pool-name">已归组</span>
        <span class="pool-count mono">{{ stats.grouped }}</span>
      </button>

      <ul class="groups scroll-area">
        <li v-for="group in groups" :key="group.id">
          <div
            class="group-row"
            :class="{ 'group-row--active': pool === group.id }"
            @click="selectGroup(group)"
            @contextmenu="openMenuFromRow(group, $event)"
          >
            <span class="group-code mono" :title="codeOf(group)">{{ codeOf(group) }}</span>
            <span class="group-faces mono" :title="`成员脸数 ${group.faces}`">{{ group.faces }}</span>
            <span v-if="group.reviewed" class="review-mark" title="已核查" aria-label="已核查">✓</span>
            <button
              class="row-menu"
              type="button"
              aria-label="组操作"
              title="组操作"
              @click="openMenuFromButton(group, $event)"
            >
              ⋯
            </button>
          </div>

          <div v-if="editing && editing.id === group.id" class="inline-editor">
            <template v-if="editing.mode === 'rename'">
              <input
                v-focus
                v-model="renameDraft"
                class="input inline-input"
                type="text"
                aria-label="组编码"
                @keydown.enter.prevent="submitRename(group.id)"
                @keydown.esc.prevent="emit('cancel-edit')"
              />
              <div class="inline-actions">
                <button
                  class="btn btn-sm btn-primary"
                  type="button"
                  :disabled="busy || !renameDraft.trim()"
                  @click="submitRename(group.id)"
                >
                  保存
                </button>
                <button class="btn btn-sm" type="button" @click="emit('cancel-edit')">取消</button>
              </div>
            </template>

            <template v-else>
              <label class="split-label">
                阈值 <span class="mono">{{ splitSim.toFixed(2) }}</span>
              </label>
              <input
                v-model.number="splitSim"
                class="split-range"
                type="range"
                min="0.7"
                max="0.85"
                step="0.01"
                aria-label="拆分阈值"
              />
              <div class="inline-actions">
                <button
                  class="btn btn-sm btn-primary"
                  type="button"
                  :disabled="busy"
                  @click="emit('submit-split', { id: group.id, sim: splitSim })"
                >
                  拆分
                </button>
                <button class="btn btn-sm" type="button" @click="emit('cancel-edit')">取消</button>
              </div>
            </template>
          </div>
        </li>
      </ul>

      <p v-if="groups.length === 0" class="groups-empty muted">暂无组</p>
    </section>

    <section class="pool-block pool-block--fixed">
      <button
        v-for="item in fixedPools"
        :key="item.pool"
        class="pool-row"
        :class="{ 'pool-row--active': pool === item.pool }"
        type="button"
        @click="emit('select-pool', item.pool)"
      >
        <span class="pool-name">{{ item.label }}</span>
        <span class="pool-count mono">{{ stats[item.pool] }}</span>
      </button>
    </section>

    <footer class="sidebar-footer">
      <span>照片总数 <span class="mono">{{ stats.photos }}</span></span>
      <span>已核查组 <span class="mono">{{ stats.reviewed }}</span></span>
    </footer>
  </nav>
</template>

<style scoped>
.group-list {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  background: var(--color-surface);
}

.pool-block {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.pool-block--fixed {
  padding: var(--space-1) 0;
  border-top: var(--border-width) solid var(--color-border);
}

.pool-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-2);
  height: var(--row-height);
  padding: 0 var(--space-2);
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  text-align: left;
  transition: var(--transition-hover);
}

.pool-row:hover {
  background: var(--color-surface-hover);
}

.pool-row--active {
  background: var(--color-accent-bg);
  font-weight: 600;
}

.pool-count {
  color: var(--color-text-muted);
}

.pool-row--active .pool-count {
  color: var(--color-accent-text);
}

.groups {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 0 var(--space-1) var(--space-1);
}

.group-row {
  display: flex;
  align-items: center;
  gap: var(--space-1);
  height: var(--row-height);
  padding: 0 var(--space-1);
  border: var(--border-width) solid transparent;
  border-radius: var(--radius);
  transition: var(--transition-hover);
  cursor: pointer;
}

.group-row:hover {
  background: var(--color-surface-hover);
}

.group-row--active {
  border-color: var(--color-accent-border);
  background: var(--color-accent-bg);
}

.group-code {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.group-faces {
  color: var(--color-text-muted);
}

.review-mark {
  color: var(--color-success);
}

.row-menu {
  width: 16px;
  height: 20px;
  padding: 0;
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  color: var(--color-text-muted);
  line-height: 16px;
}

.row-menu:hover {
  background: var(--color-surface-active);
}

.inline-editor {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-1);
  margin: var(--space-1) 0 var(--space-2);
  padding: var(--space-2);
  border: var(--border-width) solid var(--color-border);
  border-radius: var(--radius);
  background: var(--color-bg);
}

.inline-input {
  width: 100%;
}

.inline-actions {
  display: flex;
  gap: var(--space-1);
}

.split-label {
  width: 100%;
  color: var(--color-text-muted);
}

.split-range {
  width: 100%;
  accent-color: var(--color-accent);
}

.groups-empty {
  padding: var(--space-2);
}

.sidebar-footer {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
  padding: var(--space-2);
  border-top: var(--border-width) solid var(--color-border);
  color: var(--color-text-muted);
}
</style>
