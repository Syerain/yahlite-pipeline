<script setup lang="ts">
import { computed } from 'vue'
import { thumbUrl } from '../api/client'
import type { Photo } from '../api/types'

const props = defineProps<{ photo: Photo; selected: boolean }>()

const emit = defineEmits<{
  (e: 'select', event: MouseEvent): void
  (e: 'preview'): void
}>()

const scoreText = computed(() =>
  props.photo.score === null ? '分 -' : `分 ${props.photo.score.toFixed(2)}`,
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
      <span class="photo-figures mono">{{ photo.faces }} 脸 · {{ scoreText }}</span>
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
</style>
