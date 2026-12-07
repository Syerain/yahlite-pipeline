<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Group, Recommendation } from '../api/types'

const props = defineProps<{
  count: number
  groups: Group[]
  currentGroupId: number | null
  busy: boolean
  recommendations: Recommendation[]
  recommendRequested: boolean
  recommendLoading: boolean
}>()

const emit = defineEmits<{
  (e: 'move-noise'): void
  (e: 'move-solo'): void
  (e: 'move-group', gid: number): void
  (e: 'new-group'): void
  (e: 'recommend'): void
  (e: 'move-recommend', gid: number): void
  (e: 'clear'): void
}>()

const targetGroup = ref(0)

const moveTargets = computed(() =>
  props.groups.filter((group) => group.id !== props.currentGroupId),
)

function codeOf(group: Group): string {
  return group.name || `#${group.id}`
}

function nameOf(id: number, name: string): string {
  return name || `#${id}`
}

function moveToGroup(): void {
  if (targetGroup.value === 0) return
  emit('move-group', targetGroup.value)
}
</script>

<template>
  <div class="selection-panel">
    <div class="selection-bar">
      <span class="selection-count">
        已选 <span class="mono">{{ count }}</span> 张
      </span>

      <template v-if="count > 0">
        <button class="btn" type="button" :disabled="busy" @click="emit('move-noise')">
          移动到噪声池
        </button>
        <button class="btn" type="button" :disabled="busy" @click="emit('move-solo')">
          移动到独立组
        </button>
        <span class="group-picker">
          <select v-model.number="targetGroup" class="select" aria-label="选择目标组" :disabled="busy">
            <option :value="0">选择组</option>
            <option v-for="group in moveTargets" :key="group.id" :value="group.id">
              {{ codeOf(group) }}
            </option>
          </select>
          <button class="btn" type="button" :disabled="busy || targetGroup === 0" @click="moveToGroup">
            移入组
          </button>
        </span>
        <button class="btn" type="button" :disabled="busy" @click="emit('new-group')">
          新建组并移入
        </button>
        <button
          class="btn"
          type="button"
          :disabled="busy || recommendLoading"
          @click="emit('recommend')"
        >
          {{ recommendLoading ? '推荐中' : '推荐组' }}
        </button>
        <button class="btn btn-sm" type="button" @click="emit('clear')">清空选择</button>
      </template>

      <span v-else class="hint muted">单击选中，Ctrl 单击多选，Shift 单击连选</span>
    </div>

    <div v-if="count > 0 && recommendRequested" class="recommend-bar">
      <span class="muted">推荐组</span>
      <template v-if="recommendations.length > 0">
        <span v-for="rec in recommendations" :key="rec.id" class="recommend-item">
          <span class="mono">{{ nameOf(rec.id, rec.name) }}</span>
          <span class="muted mono">{{ rec.sim.toFixed(2) }}</span>
          <button
            class="btn btn-sm btn-primary"
            type="button"
            :disabled="busy"
            @click="emit('move-recommend', rec.id)"
          >
            移入
          </button>
        </span>
      </template>
      <span v-else class="muted">暂无推荐组</span>
    </div>
  </div>
</template>

<style scoped>
.selection-panel {
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.selection-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-2);
  min-height: 36px;
  padding: var(--space-1) var(--space-3);
}

.selection-count {
  font-weight: 600;
}

.group-picker {
  display: inline-flex;
  gap: var(--space-1);
}

.hint {
  color: var(--color-text-muted);
}

.recommend-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-3);
  padding: var(--space-1) var(--space-3);
  border-top: var(--border-width) solid var(--color-border-subtle);
  background: var(--color-bg);
}

.recommend-item {
  display: inline-flex;
  align-items: center;
  gap: var(--space-1);
}
</style>
