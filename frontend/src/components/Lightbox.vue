<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { imageUrl } from '../api/client'
import type { Photo } from '../api/types'

const props = defineProps<{ photos: Photo[]; index: number }>()

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'navigate', index: number): void
}>()

const failed = ref(false)
const current = computed<Photo | null>(() => props.photos[props.index] ?? null)

watch(
  () => props.index,
  () => {
    failed.value = false
  },
)

function prev(): void {
  if (props.photos.length < 2) return
  emit('navigate', (props.index - 1 + props.photos.length) % props.photos.length)
}

function next(): void {
  if (props.photos.length < 2) return
  emit('navigate', (props.index + 1) % props.photos.length)
}

function onKeydown(event: KeyboardEvent): void {
  if (event.key === 'Escape') emit('close')
  else if (event.key === 'ArrowLeft') prev()
  else if (event.key === 'ArrowRight') next()
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => window.removeEventListener('keydown', onKeydown))
</script>

<template>
  <Teleport to="body">
    <div class="lightbox" @click.self="emit('close')">
      <div
        v-if="current"
        class="lightbox-panel"
        role="dialog"
        aria-modal="true"
        :aria-label="current.file"
      >
        <header class="lightbox-header">
          <span class="lightbox-name">{{ current.file }}</span>
          <span class="lightbox-index mono">{{ index + 1 }} / {{ photos.length }}</span>
          <button class="btn btn-sm" type="button" @click="emit('close')">关闭</button>
        </header>

        <div class="lightbox-stage">
          <img
            v-if="!failed"
            class="lightbox-image"
            :src="imageUrl(current.uid)"
            :alt="current.file"
            @error="failed = true"
          />
          <p v-else class="lightbox-failed">原图加载失败</p>
        </div>

        <footer class="lightbox-footer">
          <button class="btn" type="button" :disabled="photos.length < 2" @click="prev">上一张</button>
          <button class="btn" type="button" :disabled="photos.length < 2" @click="next">下一张</button>
          <span class="muted mono">
            {{ current.uid }} · {{ current.faces }} 脸 ·
            {{ current.score === null ? '分 -' : `分 ${current.score.toFixed(2)}` }}
          </span>
        </footer>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.lightbox {
  position: fixed;
  inset: 0;
  z-index: var(--z-modal);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: var(--space-4);
  background: var(--color-overlay);
}

.lightbox-panel {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  width: min(1080px, 100%);
  max-height: 100%;
  padding: var(--space-2);
  border: var(--border-width) solid var(--color-border-strong);
  border-radius: var(--radius);
  background: var(--color-surface);
}

.lightbox-header,
.lightbox-footer {
  display: flex;
  align-items: center;
  gap: var(--space-2);
}

.lightbox-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

.lightbox-index {
  color: var(--color-text-muted);
}

.lightbox-stage {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 0;
  overflow: hidden;
  background: var(--color-surface-sunken);
}

.lightbox-image {
  display: block;
  max-width: 100%;
  max-height: calc(100vh - 160px);
  object-fit: contain;
}

.lightbox-failed {
  padding: var(--space-8);
  color: var(--color-text-muted);
}

.lightbox-footer {
  flex-wrap: wrap;
  color: var(--color-text-muted);
}
</style>
