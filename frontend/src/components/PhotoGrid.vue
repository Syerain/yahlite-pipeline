<script setup lang="ts">
import PhotoCard from './PhotoCard.vue'
import type { Photo } from '../api/types'

// tagScores 仅在标签筛选模式下传入，键为照片 uid，值为该标签上的分数
defineProps<{
  photos: Photo[]
  selected: ReadonlySet<string>
  tagScores?: ReadonlyMap<string, number>
}>()

const emit = defineEmits<{
  (e: 'select', payload: { index: number; event: MouseEvent }): void
  (e: 'preview', index: number): void
  (e: 'clear'): void
}>()
</script>

<template>
  <div class="photo-grid" @click.self="emit('clear')">
    <PhotoCard
      v-for="(photo, index) in photos"
      :key="photo.uid"
      :photo="photo"
      :selected="selected.has(photo.uid)"
      :tag-score="tagScores?.get(photo.uid)"
      @select="emit('select', { index, event: $event })"
      @preview="emit('preview', index)"
    />
  </div>
</template>

<style scoped>
.photo-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, var(--card-width));
  align-content: start;
  gap: var(--space-1);
  min-height: 100%;
  padding: var(--space-2);
}
</style>
