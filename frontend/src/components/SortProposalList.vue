<script setup lang="ts">
import { computed } from 'vue'
import { thumbUrl } from '../api/client'
import type { SubdivideProposal } from '../api/types'

type ProposalItem = { key: string; proposal: SubdivideProposal }

const props = defineProps<{
  items: ProposalItem[]
  checked: ReadonlySet<string>
  busy: boolean
}>()

const emit = defineEmits<{
  (e: 'toggle', key: string): void
  (e: 'ignore', item: ProposalItem): void
  (e: 'accept', item: ProposalItem): void
  (e: 'select-all'): void
  (e: 'clear-checked'): void
  (e: 'accept-checked'): void
}>()

// 提案里的 thumbs 可能含空字符串，只横向铺出真实代表图
const rows = computed(() =>
  props.items.map((item) => ({
    key: item.key,
    proposal: item.proposal,
    thumbs: item.proposal.thumbs.filter((thumb) => thumb !== ''),
  })),
)
</script>

<template>
  <section class="proposals" aria-label="候选子组">
    <header class="proposals-head">
      <span>候选子组 <span class="mono">{{ rows.length }}</span> 个</span>
      <span class="muted">已勾选 <span class="mono">{{ checked.size }}</span> 个</span>
      <span class="spacer"></span>
      <button class="btn btn-sm" type="button" :disabled="busy" @click="emit('select-all')">
        全选
      </button>
      <button
        class="btn btn-sm"
        type="button"
        :disabled="busy || checked.size === 0"
        @click="emit('clear-checked')"
      >
        取消勾选
      </button>
      <button
        class="btn btn-sm btn-primary"
        type="button"
        :disabled="busy || checked.size === 0"
        @click="emit('accept-checked')"
      >
        接受勾选
      </button>
    </header>

    <ul class="proposal-list">
      <li v-for="row in rows" :key="row.key" class="proposal">
        <label class="proposal-pick">
          <input
            type="checkbox"
            :checked="checked.has(row.key)"
            :disabled="busy"
            :aria-label="`勾选候选子组，人脸 ${row.proposal.n_faces} 张`"
            @change="emit('toggle', row.key)"
          />
        </label>

        <div class="proposal-body">
          <div class="proposal-figures mono">
            <span>人脸 {{ row.proposal.n_faces }}</span>
            <span class="muted">照片 {{ row.proposal.n_photos }}</span>
          </div>
          <div class="proposal-thumbs">
            <img
              v-for="(thumb, index) in row.thumbs"
              :key="index"
              class="proposal-thumb"
              :src="thumbUrl(thumb)"
              alt="候选代表图"
              width="40"
              height="40"
              loading="lazy"
              decoding="async"
            />
            <span v-if="row.thumbs.length === 0" class="proposal-thumb proposal-thumb--empty">
              无代表图
            </span>
          </div>
        </div>

        <div class="proposal-actions">
          <button
            class="btn btn-sm btn-primary"
            type="button"
            :disabled="busy"
            @click="emit('accept', row)"
          >
            接受为新组
          </button>
          <button class="btn btn-sm" type="button" :disabled="busy" @click="emit('ignore', row)">
            忽略
          </button>
        </div>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.proposals {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
}

.proposals-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-2);
  min-height: var(--control-height);
}

.proposal-list {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
}

.proposal {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  padding: var(--space-1) var(--space-2);
  border: var(--border-width) solid var(--color-border);
  border-radius: var(--radius);
  background: var(--color-surface);
}

.proposal-pick {
  display: inline-flex;
  align-items: center;
}

.proposal-body {
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
  flex: 1;
  min-width: 0;
}

.proposal-figures {
  display: flex;
  gap: var(--space-3);
}

.proposal-thumbs {
  display: flex;
  gap: var(--space-1);
  overflow: hidden;
}

.proposal-thumb {
  display: block;
  width: 40px;
  height: 40px;
  flex: none;
  border-radius: var(--radius);
  background: var(--color-surface-sunken);
  object-fit: cover;
}

.proposal-thumb--empty {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: auto;
  padding: 0 var(--space-2);
  color: var(--color-text-muted);
}

.proposal-actions {
  display: flex;
  gap: var(--space-1);
  flex: none;
}
</style>
