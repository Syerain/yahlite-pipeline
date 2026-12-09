<script setup lang="ts">
import { computed } from 'vue'
import { thumbUrl } from '../api/client'
import type { Photo } from '../api/types'

const props = defineProps<{ photo: Photo; selected: boolean; tagScore?: number }>()

const emit = defineEmits<{
  (e: 'select', event: MouseEvent): void
  (e: 'preview'): void
}>()

const scoreText = computed(() =>
  props.photo.score === null ? '分 -' : `分 ${props.photo.score.toFixed(2)}`,
)

const topTags = computed(() => {
  // 旧后端可能没有该字段，按空数组处理，此时整行不渲染、不占位
  const items = props.photo.top_tags ?? []
  return items
    .map((item) => item.label)
    .filter((label) => label !== '')
    .slice(0, 3)
})

const tagScoreText = computed(() =>
  typeof props.tagScore === 'number' ? props.tagScore.toFixed(3) : '',
)
</script>

<template>
  <article
    class="photo-card"
    :class="{ 'photo-card--selected': selected }"
    :title="photo.file"
    @click="emit('select', $event)"
  >
    <div class="thumb-box">
      <img
        v-if="photo.thumb"
        class="thumb"
        :src="thumbUrl(photo.thumb)"
        :alt="photo.file"
        width="96"
        height="96"
        loading="lazy"
        decoding="async"
      />
      <div v-else class="thumb thumb--empty">无缩略图</div>
      <button class="preview-btn" type="button" title="查看原图" @click.stop="emit('preview')">
        查看
      </button>
    </div>
    <div class="photo-meta">
      <span class="photo-name">{{ photo.file }}</span>
      <!-- 标签模式下 photo.score 已是标签分，避免同一数值出现两次 -->
      <span class="photo-figures mono">
        {{ tagScoreText ? `${photo.faces} 脸` : `${photo.faces} 脸 · ${scoreText}` }}
      </span>
      <span v-if="tagScoreText" class="photo-tag-score mono">标签分 {{ tagScoreText }}</span>
      <span v-if="topTags.length" class="photo-tags" :title="topTags.join('、')">
        {{ topTags.join(' · ') }}
      </span>
    </div>
  </article>
</template>

<style scoped>
.photo-card {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
  width: var(--card-width);
  padding: var(--space-1);
  border: var(--border-width) solid var(--color-border-subtle);
  border-radius: var(--radius);
  background: var(--color-surface);
  transition: var(--transition-hover);
  cursor: pointer;
}

.photo-card:hover {
  background: var(--color-surface-hover);
}

.photo-card--selected {
  border-color: var(--color-accent);
  background: var(--color-accent-bg);
}

.thumb-box {
  position: relative;
  width: var(--thumb-size);
  height: var(--thumb-size);
  overflow: hidden;
  border-radius: var(--radius);
  background: var(--color-surface-sunken);
}

.thumb {
  display: block;
  width: var(--thumb-size);
  height: var(--thumb-size);
  object-fit: cover;
}

.thumb--empty {
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--color-text-muted);
}

.preview-btn {
  position: absolute;
  top: var(--space-1);
  right: var(--space-1);
  height: 20px;
  padding: 0 var(--space-1);
  border: var(--border-width) solid var(--color-border-strong);
  border-radius: var(--radius);
  background: var(--color-surface);
  font-size: var(--font-size);
  line-height: 16px;
}

.photo-meta {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.photo-name {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.photo-figures {
  color: var(--color-text-muted);
  font-size: var(--font-size);
  line-height: var(--line-height);
}

/* 选中标签上的分数，是标签模式与池模式的区别所在，故用强调色 */
.photo-tag-score {
  color: var(--color-accent-text);
  font-size: var(--font-size);
  line-height: var(--line-height);
}

/* 标签摘要行比正文小一号，超出宽度省略，卡片实际可用宽度约 104px */
.photo-tags {
  overflow: hidden;
  color: var(--color-text-muted);
  font-size: calc(var(--font-size) - 1px);
  line-height: var(--line-height);
  white-space: nowrap;
  text-overflow: ellipsis;
}
</style>
