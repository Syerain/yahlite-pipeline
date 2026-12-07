<script setup lang="ts">
import type { TriageSuggestion } from '../api/types'
import EmptyState from './EmptyState.vue'

defineProps<{ suggestions: TriageSuggestion[]; busy: boolean }>()

const emit = defineEmits<{
  (e: 'adopt', item: TriageSuggestion): void
  (e: 'adopt-all'): void
}>()

function nameOf(id: number, name: string): string {
  return name || `#${id}`
}

function viaText(via: TriageSuggestion['via']): string {
  return via === 'face' ? '人脸' : '场景'
}
</script>

<template>
  <section class="suggest" aria-label="归组建议">
    <header class="suggest-head">
      <span>归组建议 <span class="mono">{{ suggestions.length }}</span> 条</span>
      <span class="spacer"></span>
      <button
        class="btn btn-sm btn-primary"
        type="button"
        :disabled="busy || suggestions.length === 0"
        @click="emit('adopt-all')"
      >
        全部采用
      </button>
    </header>

    <EmptyState
      v-if="suggestions.length === 0"
      message="没有可用的归组建议"
      hint="所选照片与人脸、场景都不够相似，可点击左栏组直接移入"
    />

    <template v-else>
      <div class="suggest-cols muted">
        <span>文件名</span>
        <span>建议组</span>
        <span class="col-num">得分</span>
        <span class="col-num">依据</span>
        <span></span>
      </div>

      <ul class="suggest-list scroll-area">
        <li v-for="item in suggestions" :key="item.uid" class="suggest-row">
          <span class="suggest-file" :title="item.file">{{ item.file }}</span>
          <span class="suggest-group mono" :title="nameOf(item.gid, item.gname)">
            {{ nameOf(item.gid, item.gname) }}
          </span>
          <span class="col-num mono" title="相似度得分">{{ item.score.toFixed(2) }}</span>
          <span class="col-num mono" :title="item.via">{{ viaText(item.via) }}</span>
          <button class="btn btn-sm" type="button" :disabled="busy" @click="emit('adopt', item)">
            采用
          </button>
        </li>
      </ul>
    </template>
  </section>
</template>

<style scoped>
.suggest {
  flex: none;
  padding: var(--space-1) var(--space-3) var(--space-2);
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-bg);
}

.suggest-head {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  min-height: var(--control-height);
}

.suggest-cols,
.suggest-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 96px 40px 32px auto;
  align-items: center;
  gap: var(--space-2);
}

.suggest-cols {
  height: var(--control-height);
  border-bottom: var(--border-width) solid var(--color-border-subtle);
}

.col-num {
  text-align: right;
}

.suggest-list {
  max-height: calc(var(--control-height) * 6);
  overflow-y: auto;
}

.suggest-row {
  height: var(--row-height);
  border-bottom: var(--border-width) solid var(--color-border-subtle);
}

.suggest-row:last-child {
  border-bottom: 0;
}

.suggest-file {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.suggest-group {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
</style>
