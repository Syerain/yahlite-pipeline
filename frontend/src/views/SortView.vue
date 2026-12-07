<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  acceptSubgroups,
  errorText,
  fetchSortState,
  movePhotos,
  subdivideNoise,
  triageSuggest,
} from '../api/client'
import type { SortGroup, SubdivideProposal, TriageSuggestion } from '../api/types'
import EmptyState from '../components/EmptyState.vue'
import Lightbox from '../components/Lightbox.vue'
import PhotoGrid from '../components/PhotoGrid.vue'
import SortGroupRail from '../components/SortGroupRail.vue'
import SortProposalList from '../components/SortProposalList.vue'
import SortSuggestList from '../components/SortSuggestList.vue'
import Toast from '../components/Toast.vue'
import { PAGE_SIZE, usePhotoPool } from '../composables/usePhotoPool'
import { useSelection } from '../composables/useSelection'
import { useToast } from '../composables/useToast'

type SortMode = 'sort' | 'subdivide'
type ProposalItem = { key: string; proposal: SubdivideProposal }

const MODE_OPTIONS: { value: SortMode; label: string }[] = [
  { value: 'sort', label: '分拣' },
  { value: 'subdivide', label: '细分' },
]

const route = useRoute()
const router = useRouter()
const toast = useToast()

// 噪声池网格复用工作台的取数与选择逻辑，每页 80 张由后端决定
const {
  photos,
  total,
  page,
  loading: photosLoading,
  totalPages,
  reload: reloadPhotos,
  setPage,
} = usePhotoPool()
const { selected, count, click: selectClick, clear: clearSelection, uids } = useSelection()

const mode = ref<SortMode>(modeOfQuery())

const groups = ref<SortGroup[]>([])
const groupsLoading = ref(false)
const currentGroupId = ref<number | null>(null)

const suggestions = ref<TriageSuggestion[]>([])
const suggestRequested = ref(false)
const suggestLoading = ref(false)

const sim = ref(0.65)
const proposals = ref<SubdivideProposal[]>([])
const noiseFaces = ref(0)
const analyzed = ref(false)
const analyzeLoading = ref(false)
const checked = ref<Set<string>>(new Set())

const busy = ref(false)
const lightboxIndex = ref<number | null>(null)

const proposalItems = computed<ProposalItem[]>(() =>
  proposals.value.map((proposal) => ({ key: proposalKey(proposal), proposal })),
)

function modeOfQuery(): SortMode {
  const raw = route.query.mode
  const value = Array.isArray(raw) ? raw[0] : raw
  return value === 'subdivide' ? 'subdivide' : 'sort'
}

function setMode(next: SortMode): void {
  if (mode.value === next) return
  mode.value = next
  void router.replace({ query: { ...route.query, mode: next } })
}

function proposalKey(proposal: SubdivideProposal): string {
  return proposal.face_ids.join('-')
}

function nameOf(id: number, name: string): string {
  return name || `#${id}`
}

function labelOf(id: number): string {
  const group = groups.value.find((item) => item.id === id)
  return group ? nameOf(group.id, group.name) : `#${id}`
}

async function loadGroups(): Promise<void> {
  groupsLoading.value = true
  try {
    const state = await fetchSortState()
    groups.value = state.groups
    if (currentGroupId.value !== null && !groups.value.some((g) => g.id === currentGroupId.value)) {
      currentGroupId.value = null
    }
  } finally {
    groupsLoading.value = false
  }
}

async function refreshAll(): Promise<void> {
  await Promise.all([loadGroups(), reloadPhotos()])
}

async function refreshAllSafe(): Promise<void> {
  try {
    await refreshAll()
  } catch (error) {
    toast.error(errorText(error))
  }
}

function clearSelectionAndSuggest(): void {
  clearSelection()
  suggestions.value = []
  suggestRequested.value = false
}

// 单条采用后把该 uid 从选择集里摘掉，避免已移走的照片还计入已选张数
function dropUid(uid: string): void {
  if (!selected.value.has(uid)) return
  const next = new Set(selected.value)
  next.delete(uid)
  selected.value = next
}

function onSelect(payload: { index: number; event: MouseEvent }): void {
  const uid = photos.value[payload.index]?.uid
  if (!uid) return
  selectClick(
    uid,
    payload.index,
    photos.value.map((photo) => photo.uid),
    payload.event,
  )
}

async function goPage(next: number): Promise<void> {
  if (photosLoading.value) return
  try {
    await setPage(next)
    clearSelectionAndSuggest()
  } catch (error) {
    toast.error(errorText(error))
  }
}

// 左栏点击：有选中照片就直接移入，没有则只设为当前目标组
function activateGroup(id: number): void {
  if (busy.value) return
  if (count.value > 0) {
    void moveSelectionTo(id)
    return
  }
  currentGroupId.value = id
}

function moveSelectionToCurrent(): void {
  const gid = currentGroupId.value
  if (gid === null) {
    toast.info('先在左栏选择目标组')
    return
  }
  void moveSelectionTo(gid)
}

async function moveSelectionTo(gid: number): Promise<void> {
  const list = uids()
  if (list.length === 0 || busy.value) return
  const label = labelOf(gid)
  currentGroupId.value = gid
  busy.value = true
  let moved = 0
  try {
    const result = await movePhotos(list, gid)
    moved = result.moved
  } catch (error) {
    toast.error(errorText(error))
    busy.value = false
    return
  }
  busy.value = false
  clearSelectionAndSuggest()
  toast.success(`已移入 ${moved} 张到 ${label}`)
  await refreshAllSafe()
}

async function generateSuggestions(): Promise<void> {
  const list = uids()
  if (list.length === 0 || suggestLoading.value) return
  suggestLoading.value = true
  try {
    const result = await triageSuggest(list)
    suggestions.value = result.suggestions
    suggestRequested.value = true
  } catch (error) {
    toast.error(errorText(error))
  } finally {
    suggestLoading.value = false
  }
}

async function adoptSuggestion(item: TriageSuggestion): Promise<void> {
  if (busy.value) return
  busy.value = true
  let moved = 0
  try {
    const result = await movePhotos([item.uid], item.gid)
    moved = result.moved
  } catch (error) {
    toast.error(errorText(error))
    busy.value = false
    return
  }
  busy.value = false
  suggestions.value = suggestions.value.filter((entry) => entry.uid !== item.uid)
  dropUid(item.uid)
  toast.success(`已移入 ${moved} 张到 ${nameOf(item.gid, item.gname)}`)
  await refreshAllSafe()
}

async function adoptAllSuggestions(): Promise<void> {
  if (suggestions.value.length === 0 || busy.value) return
  // 同一目标组的多条建议合并成一次 /api/move 请求
  const byGroup = new Map<number, string[]>()
  for (const item of suggestions.value) {
    const list = byGroup.get(item.gid) ?? []
    list.push(item.uid)
    byGroup.set(item.gid, list)
  }
  busy.value = true
  let moved = 0
  try {
    for (const [gid, list] of byGroup) {
      const result = await movePhotos(list, gid)
      moved += result.moved
    }
  } catch (error) {
    toast.error(errorText(error))
    busy.value = false
    clearSelectionAndSuggest()
    await refreshAllSafe()
    return
  }
  busy.value = false
  clearSelectionAndSuggest()
  toast.success(`已采用全部建议，移入 ${moved} 张`)
  await refreshAllSafe()
}

async function analyze(): Promise<void> {
  if (analyzeLoading.value || busy.value) return
  analyzeLoading.value = true
  try {
    const result = await subdivideNoise(sim.value)
    proposals.value = result.proposals
    noiseFaces.value = result.noise_faces
    analyzed.value = true
    checked.value = new Set()
  } catch (error) {
    toast.error(errorText(error))
  } finally {
    analyzeLoading.value = false
  }
}

function toggleChecked(key: string): void {
  const next = new Set(checked.value)
  if (next.has(key)) next.delete(key)
  else next.add(key)
  checked.value = next
}

function selectAll(): void {
  checked.value = new Set(proposalItems.value.map((item) => item.key))
}

function clearChecked(): void {
  checked.value = new Set()
}

function ignoreProposal(item: ProposalItem): void {
  proposals.value = proposals.value.filter((entry) => proposalKey(entry) !== item.key)
  const next = new Set(checked.value)
  next.delete(item.key)
  checked.value = next
}

function acceptChecked(): void {
  const targets = proposalItems.value
    .filter((item) => checked.value.has(item.key))
    .map((item) => item.proposal)
  void acceptProposals(targets)
}

function acceptProposal(item: ProposalItem): void {
  void acceptProposals([item.proposal])
}

async function acceptProposals(targets: SubdivideProposal[]): Promise<void> {
  if (targets.length === 0 || busy.value) return
  busy.value = true
  let created = 0
  try {
    const result = await acceptSubgroups(targets.map((item) => item.face_ids))
    created = result.created.length
  } catch (error) {
    toast.error(errorText(error))
    busy.value = false
    return
  }
  busy.value = false
  checked.value = new Set()
  if (created > 0) toast.success(`已新建 ${created} 个组`)
  else toast.info('后端没有新建组')
  await refreshAllSafe()
  // 已接受的人脸离开噪声池，重算一次让提案与可聚类人脸数保持准确
  await analyze()
}

onMounted(() => {
  void refreshAllSafe()
})
</script>

<template>
  <div class="sort-view">
    <header class="sort-header">
      <h1 class="sort-title">机械分拣</h1>
      <div class="segmented" role="tablist" aria-label="分拣模式">
        <button
          v-for="option in MODE_OPTIONS"
          :key="option.value"
          class="segmented-btn"
          :class="{ 'segmented-btn--active': mode === option.value }"
          type="button"
          role="tab"
          :aria-selected="mode === option.value"
          @click="setMode(option.value)"
        >
          {{ option.label }}
        </button>
      </div>
      <span class="spacer"></span>
      <span class="muted">噪声池 <span class="mono">{{ total }}</span> 张</span>
      <span v-if="groupsLoading" class="muted">组信息更新中</span>
      <button class="btn btn-sm" type="button" :disabled="busy || photosLoading" @click="refreshAllSafe">
        刷新
      </button>
    </header>

    <div v-if="mode === 'sort'" class="sort-body">
      <aside class="sort-rail">
        <SortGroupRail
          :groups="groups"
          :current-id="currentGroupId"
          :selected-count="count"
          :busy="busy"
          @activate="activateGroup"
        />
      </aside>

      <section class="sort-main">
        <div class="sort-toolbar">
          <span class="selection-count">已选 <span class="mono">{{ count }}</span> 张</span>
          <template v-if="count > 0">
            <button
              class="btn btn-sm"
              type="button"
              :disabled="busy || suggestLoading"
              @click="generateSuggestions"
            >
              {{ suggestLoading ? '生成中' : '生成建议' }}
            </button>
            <button
              class="btn btn-sm"
              type="button"
              :disabled="busy || currentGroupId === null"
              @click="moveSelectionToCurrent"
            >
              移入目标组
            </button>
            <button class="btn btn-sm" type="button" @click="clearSelectionAndSuggest">
              清空选择
            </button>
          </template>
          <span v-else class="muted">单击选中，Ctrl 单击多选；选中后点击左栏组即可移入</span>
        </div>

        <SortSuggestList
          v-if="suggestRequested"
          :suggestions="suggestions"
          :busy="busy"
          @adopt="adoptSuggestion"
          @adopt-all="adoptAllSuggestions"
        />

        <div class="grid-wrap scroll-area" @click.self="clearSelectionAndSuggest">
          <p v-if="photosLoading && photos.length === 0" class="grid-status muted">加载中</p>
          <EmptyState
            v-else-if="photos.length === 0"
            message="噪声池没有可处理的照片"
            hint="在工作台把照片移回噪声池，或切到细分模式聚组"
          />
          <PhotoGrid
            v-else
            :photos="photos"
            :selected="selected"
            @select="onSelect"
            @preview="lightboxIndex = $event"
            @clear="clearSelectionAndSuggest"
          />
        </div>

        <footer class="pagination">
          <button
            class="btn btn-sm"
            type="button"
            :disabled="page === 0 || photosLoading"
            @click="goPage(page - 1)"
          >
            上一页
          </button>
          <span class="mono">第 {{ page + 1 }} / {{ totalPages }} 页</span>
          <button
            class="btn btn-sm"
            type="button"
            :disabled="page >= totalPages - 1 || photosLoading"
            @click="goPage(page + 1)"
          >
            下一页
          </button>
          <span class="spacer"></span>
          <span class="muted">
            每页 {{ PAGE_SIZE }} 张 · 共 <span class="mono">{{ total }}</span> 张 · 已选
            <span class="mono">{{ count }}</span> 张
          </span>
        </footer>
      </section>
    </div>

    <div v-else class="sort-body sort-body--single">
      <section class="sort-main">
        <div class="sort-toolbar">
          <label class="threshold">
            阈值
            <input
              v-model.number="sim"
              class="threshold-range"
              type="range"
              min="0.6"
              max="0.85"
              step="0.01"
              aria-label="细分相似度阈值"
            />
            <span class="mono">{{ sim.toFixed(2) }}</span>
          </label>
          <button
            class="btn btn-sm btn-primary"
            type="button"
            :disabled="analyzeLoading || busy"
            @click="analyze"
          >
            {{ analyzeLoading ? '分析中' : '分析' }}
          </button>
          <span class="spacer"></span>
          <span class="muted">噪声池照片 <span class="mono">{{ total }}</span> 张</span>
          <span class="muted">
            可聚类人脸 <span class="mono">{{ analyzed ? noiseFaces : '-' }}</span>
          </span>
        </div>

        <div class="proposal-wrap scroll-area">
          <p v-if="analyzeLoading && proposalItems.length === 0" class="grid-status muted">
            分析中
          </p>
          <EmptyState
            v-else-if="!analyzed"
            message="尚未分析噪声池"
            hint="设定阈值后点击分析，彼此相似的陌生人脸会聚成候选子组"
          />
          <EmptyState
            v-else-if="proposalItems.length === 0"
            message="当前阈值下没有候选子组"
            hint="调低阈值后重新分析，或确认噪声池里还有待处理的人脸"
          />
          <SortProposalList
            v-else
            :items="proposalItems"
            :checked="checked"
            :busy="busy"
            @toggle="toggleChecked"
            @ignore="ignoreProposal"
            @accept="acceptProposal"
            @select-all="selectAll"
            @clear-checked="clearChecked"
            @accept-checked="acceptChecked"
          />
        </div>
      </section>
    </div>

    <Lightbox
      v-if="lightboxIndex !== null"
      :photos="photos"
      :index="lightboxIndex"
      @navigate="lightboxIndex = $event"
      @close="lightboxIndex = null"
    />

    <Toast :toasts="toast.toasts.value" @dismiss="toast.dismiss" />
  </div>
</template>

<style scoped>
.sort-view {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}

.sort-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-2);
  min-height: var(--header-height);
  padding: var(--space-1) var(--space-3);
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.sort-title {
  font-family: var(--font-mono);
  font-size: var(--font-size);
  font-weight: 600;
}

.segmented {
  display: inline-flex;
  overflow: hidden;
  border: var(--border-width) solid var(--color-border-strong);
  border-radius: var(--radius);
}

.segmented-btn {
  height: var(--control-height);
  padding: 0 var(--space-3);
  border: 0;
  background: var(--color-surface);
  color: var(--color-text);
  transition: var(--transition-hover);
}

.segmented-btn:hover {
  background: var(--color-surface-hover);
}

.segmented-btn--active {
  background: var(--color-accent-bg);
  color: var(--color-accent-text);
  font-weight: 600;
}

.sort-body {
  display: grid;
  grid-template-columns: var(--sidebar-width) minmax(0, 1fr);
  flex: 1;
  min-height: 0;
}

.sort-body--single {
  grid-template-columns: minmax(0, 1fr);
}

.sort-rail {
  min-height: 0;
  border-right: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.sort-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
}

.sort-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-2);
  min-height: 36px;
  padding: var(--space-1) var(--space-3);
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.selection-count {
  font-weight: 600;
}

.grid-wrap {
  flex: 1;
  min-height: 0;
  overflow: auto;
}

.grid-status {
  padding: var(--space-4);
}

.proposal-wrap {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: var(--space-2);
}

.pagination {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  min-height: var(--pagination-height);
  padding: 0 var(--space-3);
  border-top: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.threshold {
  display: inline-flex;
  align-items: center;
  gap: var(--space-2);
}

.threshold-range {
  width: 160px;
  accent-color: var(--color-accent);
}
</style>
