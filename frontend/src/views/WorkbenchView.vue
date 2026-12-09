<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { errorText, movePhotos, recommendGroups } from '../api/client'
import type { Group, MoveTarget, Photo, Pool, Recommendation, Tag } from '../api/types'
import ConfirmDialog from '../components/ConfirmDialog.vue'
import ContextMenu from '../components/ContextMenu.vue'
import EmptyState from '../components/EmptyState.vue'
import GroupList from '../components/GroupList.vue'
import Lightbox from '../components/Lightbox.vue'
import PhotoGrid from '../components/PhotoGrid.vue'
import SelectionBar from '../components/SelectionBar.vue'
import TagPanel from '../components/TagPanel.vue'
import Toast from '../components/Toast.vue'
import { useGroups } from '../composables/useGroups'
import { usePhotoPool } from '../composables/usePhotoPool'
import { useSelection } from '../composables/useSelection'
import { useTags } from '../composables/useTags'
import { useToast } from '../composables/useToast'
import type { GroupEdit, MenuItem } from '../types/ui'

const groupsApi = useGroups()
const photoPool = usePhotoPool()
const selection = useSelection()
const tagsApi = useTags()
const toast = useToast()

const { groups, stats, loading: groupsLoading } = groupsApi
const {
  pool,
  page,
  photos,
  total,
  loading: photosLoading,
  totalPages,
  reload: reloadPhotos,
  setPool,
  setPage,
} = photoPool
const {
  tags,
  selected: selectedTag,
  photos: tagPhotos,
  total: tagTotal,
  page: tagPage,
  loading: tagsLoading,
  photosLoading: tagPhotosLoading,
  totalPages: tagTotalPages,
} = tagsApi
const {
  selected: selectedSet,
  count,
  click: selectClick,
  clear: clearSelection,
  uids: selectedUids,
} = selection

const busy = ref(false)
const editing = ref<GroupEdit | null>(null)
const menu = ref<{ group: Group; x: number; y: number } | null>(null)
const pendingDelete = ref<Group | null>(null)
const lightboxIndex = ref<number | null>(null)
const recommendations = ref<Recommendation[]>([])
const recommendRequested = ref(false)
const recommendLoading = ref(false)

const currentGroup = computed<Group | null>(() => {
  if (typeof pool.value !== 'number') return null
  return groups.value.find((group) => group.id === pool.value) ?? null
})

const poolTitle = computed(() => {
  if (typeof pool.value === 'number') {
    return currentGroup.value ? codeOf(currentGroup.value) : `#${pool.value}`
  }
  if (pool.value === 'noise') return '噪声池'
  if (pool.value === 'solo') return '独立组'
  return '非人像池'
})

const emptyMessage = computed(() => {
  if (selectedTag.value) return `标签 ${selectedTag.value.label} 暂无照片`
  if (typeof pool.value === 'number') {
    return currentGroup.value ? `组 ${codeOf(currentGroup.value)} 暂无照片` : '该组已不存在'
  }
  if (pool.value === 'noise') return '噪声池暂无照片'
  if (pool.value === 'solo') return '独立组暂无照片'
  return '非人像池暂无照片'
})

const tagMode = computed(() => selectedTag.value !== null)

const headerTitle = computed(() => (selectedTag.value ? selectedTag.value.label : poolTitle.value))

// 标签模式与池模式共用同一套网格、选择与分页，仅数据源在此切换
const shownPhotos = computed<Photo[]>(() => (tagMode.value ? tagPhotos.value : photos.value))
const shownTotal = computed(() => (tagMode.value ? tagTotal.value : total.value))
const shownPage = computed(() => (tagMode.value ? tagPage.value : page.value))
const shownTotalPages = computed(() => (tagMode.value ? tagTotalPages.value : totalPages.value))
const shownLoading = computed(() => (tagMode.value ? tagPhotosLoading.value : photosLoading.value))

// 标签分只在筛选模式下传给卡片，避免与 Photo.score 含义混用
const tagScores = computed<ReadonlyMap<string, number> | undefined>(() => {
  if (!tagMode.value) return undefined
  return new Map(tagPhotos.value.map((photo) => [photo.uid, photo.score]))
})

const menuItems = computed<MenuItem[]>(() => {
  const group = menu.value?.group
  if (!group) return []
  return [
    { key: 'rename', label: '重命名' },
    { key: 'review', label: group.reviewed ? '取消核查' : '标记核查' },
    { key: 'split', label: '按阈值拆分' },
    { key: 'delete', label: '删除组', danger: true },
  ]
})

function codeOf(group: Group): string {
  return group.name || `#${group.id}`
}

async function refreshData(): Promise<void> {
  try {
    await Promise.all([groupsApi.reload(), reloadPhotos(), tagsApi.reload()])
    // 标签列表重载后选中项可能已失效，故随后再取一次标签照片
    if (tagMode.value) await tagsApi.reloadPhotos()
  } catch (error) {
    toast.error(errorText(error))
  }
}

// 写操作统一串行，失败只留一条可关闭提示，不使用浏览器弹窗
async function write(action: () => Promise<void>, successText?: string): Promise<boolean> {
  if (busy.value) return false
  busy.value = true
  try {
    await action()
    if (successText) toast.success(successText)
    return true
  } catch (error) {
    toast.error(errorText(error))
    return false
  } finally {
    busy.value = false
  }
}

function clearSelectionAndRecs(): void {
  clearSelection()
  recommendations.value = []
  recommendRequested.value = false
}

async function selectPool(next: Pool): Promise<void> {
  // 已在筛选模式时点回原池，只退出筛选，不重置池页码
  if (next === pool.value) {
    if (!tagMode.value) return
    tagsApi.exit()
    clearSelectionAndRecs()
    editing.value = null
    try {
      await reloadPhotos()
    } catch (error) {
      toast.error(errorText(error))
    }
    return
  }
  clearSelectionAndRecs()
  editing.value = null
  // 切池即离开标签筛选，池才是主区归属
  tagsApi.exit()
  try {
    await setPool(next)
  } catch (error) {
    toast.error(errorText(error))
  }
}

function selectGroup(id: number): void {
  void selectPool(id)
}

function selectGrouped(): void {
  const first = groups.value[0]
  if (!first) {
    toast.info('暂无已归组照片')
    return
  }
  void selectPool(first.id)
}

async function goPage(next: number): Promise<void> {
  try {
    if (tagMode.value) await tagsApi.setPage(next)
    else await setPage(next)
    clearSelectionAndRecs()
  } catch (error) {
    toast.error(errorText(error))
  }
}

async function selectTag(tag: Tag): Promise<void> {
  if (selectedTag.value?.id === tag.id) return
  // 换标签等于换数据集，页码与选择集都必须归零
  clearSelectionAndRecs()
  editing.value = null
  try {
    await tagsApi.select(tag)
  } catch (error) {
    toast.error(errorText(error))
  }
}

// 退出筛选只清标签侧状态；pool 未在筛选期间改动，故回到进入前的池
async function exitTagMode(): Promise<void> {
  tagsApi.exit()
  clearSelectionAndRecs()
  try {
    await reloadPhotos()
  } catch (error) {
    toast.error(errorText(error))
  }
}

function onSelect(payload: { index: number; event: MouseEvent }): void {
  const uid = shownPhotos.value[payload.index]?.uid
  if (!uid) return
  selectClick(
    uid,
    payload.index,
    shownPhotos.value.map((photo) => photo.uid),
    payload.event,
  )
}

async function moveSelected(target: MoveTarget): Promise<void> {
  const uids = selectedUids()
  if (uids.length === 0) return
  const ok = await write(async () => {
    const result = await movePhotos(uids, target)
    if (result.moved !== uids.length) {
      toast.info(`后端返回已移动 ${result.moved} 张`)
    }
  }, `已移动 ${uids.length} 张`)
  if (!ok) return
  clearSelectionAndRecs()
  await refreshData()
}

async function createGroupAndMove(): Promise<void> {
  const uids = selectedUids()
  if (uids.length === 0 || busy.value) return
  busy.value = true
  try {
    const created = await groupsApi.create()
    const result = await movePhotos(uids, created.id)
    toast.success(`已新建组 ${created.name} 并移入 ${result.moved} 张`)
    clearSelectionAndRecs()
    await refreshData()
  } catch (error) {
    toast.error(errorText(error))
  } finally {
    busy.value = false
  }
}

async function loadRecommendations(): Promise<void> {
  const uids = selectedUids()
  if (uids.length === 0 || recommendLoading.value) return
  recommendLoading.value = true
  try {
    const result = await recommendGroups(uids)
    recommendations.value = result.recs
    recommendRequested.value = true
  } catch (error) {
    toast.error(errorText(error))
  } finally {
    recommendLoading.value = false
  }
}

async function toggleReview(group: Group): Promise<void> {
  await write(
    () => groupsApi.review(group.id, !group.reviewed),
    group.reviewed ? '已取消核查' : '已标记核查',
  )
}

function openGroupMenu(payload: { group: Group; x: number; y: number }): void {
  menu.value = payload
}

function onMenuSelect(key: string): void {
  const group = menu.value?.group
  menu.value = null
  if (!group) return
  if (key === 'rename') editing.value = { id: group.id, mode: 'rename' }
  else if (key === 'review') void toggleReview(group)
  else if (key === 'split') editing.value = { id: group.id, mode: 'split' }
  else if (key === 'delete') pendingDelete.value = group
}

async function submitRename(payload: { id: number; name: string }): Promise<void> {
  const ok = await write(() => groupsApi.rename(payload.id, payload.name), '组编码已更新')
  if (ok) editing.value = null
}

async function submitSplit(payload: { id: number; sim: number }): Promise<void> {
  if (busy.value) return
  busy.value = true
  try {
    const result = await groupsApi.split(payload.id, payload.sim)
    if (!result.ok) {
      toast.error(result.error || '拆分未完成')
      return
    }
    const created = result.new_groups?.length ?? 0
    const residual = result.residual ?? 0
    toast.success(`已拆出 ${created} 个组，原组剩余 ${residual} 张脸`)
    editing.value = null
    await refreshData()
  } catch (error) {
    toast.error(errorText(error))
  } finally {
    busy.value = false
  }
}

async function confirmDelete(): Promise<void> {
  const group = pendingDelete.value
  if (!group) return
  pendingDelete.value = null
  const wasActive = pool.value === group.id
  const ok = await write(() => groupsApi.remove(group.id), `已删除组 ${codeOf(group)}`)
  if (!ok) return
  if (wasActive) {
    clearSelectionAndRecs()
    editing.value = null
    try {
      await setPool('noise')
    } catch (error) {
      toast.error(errorText(error))
    }
  }
}

onMounted(() => {
  void refreshData()
})
</script>

<template>
  <div class="workbench">
    <aside class="workbench-sidebar">
      <div class="sidebar-pools">
        <GroupList
          :groups="groups"
          :stats="stats"
          :pool="pool"
          :editing="editing"
          :busy="busy"
          @select-pool="selectPool"
          @select-group="selectGroup"
          @select-grouped="selectGrouped"
          @open-menu="openGroupMenu"
          @submit-rename="submitRename"
          @submit-split="submitSplit"
          @cancel-edit="editing = null"
        />
      </div>
      <TagPanel
        :tags="tags"
        :selected-id="selectedTag ? selectedTag.id : null"
        :loading="tagsLoading"
        @select="selectTag"
      />
    </aside>

    <section class="workbench-main">
      <div class="pool-header">
        <h1 class="pool-title" :class="{ 'pool-title--plain': tagMode }">{{ headerTitle }}</h1>
        <span v-if="tagMode" class="muted">
          命中 <span class="mono">{{ shownTotal }}</span> 张
        </span>
        <span v-else class="muted">共 <span class="mono">{{ shownTotal }}</span> 张</span>
        <span v-if="groupsLoading" class="muted">组信息更新中</span>
        <button v-if="tagMode" class="btn btn-sm" type="button" @click="exitTagMode">
          退出筛选
        </button>
        <span class="spacer"></span>
        <template v-if="currentGroup && !tagMode">
          <button
            class="btn btn-sm"
            type="button"
            :disabled="busy"
            @click="editing = { id: currentGroup.id, mode: 'rename' }"
          >
            重命名
          </button>
          <button class="btn btn-sm" type="button" :disabled="busy" @click="toggleReview(currentGroup)">
            {{ currentGroup.reviewed ? '取消核查' : '标记核查' }}
          </button>
          <button
            class="btn btn-sm"
            type="button"
            :disabled="busy"
            @click="editing = { id: currentGroup.id, mode: 'split' }"
          >
            按阈值拆分
          </button>
          <button
            class="btn btn-sm btn-danger"
            type="button"
            :disabled="busy"
            @click="pendingDelete = currentGroup"
          >
            删除组
          </button>
        </template>
        <button class="btn btn-sm" type="button" :disabled="shownLoading" @click="refreshData">
          刷新
        </button>
      </div>

      <SelectionBar
        :count="count"
        :groups="groups"
        :current-group-id="currentGroup ? currentGroup.id : null"
        :busy="busy"
        :recommendations="recommendations"
        :recommend-requested="recommendRequested"
        :recommend-loading="recommendLoading"
        @move-noise="moveSelected('noise')"
        @move-solo="moveSelected('solo')"
        @move-group="moveSelected"
        @new-group="createGroupAndMove"
        @recommend="loadRecommendations"
        @move-recommend="moveSelected"
        @clear="clearSelectionAndRecs"
      />

      <div class="grid-wrap scroll-area" @click.self="clearSelectionAndRecs">
        <p v-if="shownLoading && shownPhotos.length === 0" class="grid-status muted">加载中</p>
        <EmptyState
          v-else-if="shownPhotos.length === 0"
          :message="emptyMessage"
          :hint="tagMode ? '换一个标签，或退出筛选回到原池' : '切换左侧的池或组，或调整分页'"
        />
        <PhotoGrid
          v-else
          :photos="shownPhotos"
          :selected="selectedSet"
          :tag-scores="tagScores"
          @select="onSelect"
          @preview="lightboxIndex = $event"
          @clear="clearSelectionAndRecs"
        />
      </div>

      <footer class="pagination">
        <button
          class="btn btn-sm"
          type="button"
          :disabled="shownPage === 0 || shownLoading"
          @click="goPage(shownPage - 1)"
        >
          上一页
        </button>
        <span class="mono">第 {{ shownPage + 1 }} / {{ shownTotalPages }} 页</span>
        <button
          class="btn btn-sm"
          type="button"
          :disabled="shownPage >= shownTotalPages - 1 || shownLoading"
          @click="goPage(shownPage + 1)"
        >
          下一页
        </button>
        <span class="spacer"></span>
        <span class="muted">每页 80 张 · 已选 <span class="mono">{{ count }}</span> 张</span>
      </footer>
    </section>

    <ContextMenu
      v-if="menu"
      :x="menu.x"
      :y="menu.y"
      :items="menuItems"
      @select="onMenuSelect"
      @close="menu = null"
    />

    <ConfirmDialog
      v-if="pendingDelete"
      title="删除组"
      :message="`删除组 ${codeOf(pendingDelete)}？该组人脸与照片归属会被清空，操作不可撤销。`"
      confirm-label="删除"
      danger
      @confirm="confirmDelete"
      @cancel="pendingDelete = null"
    />

    <Lightbox
      v-if="lightboxIndex !== null"
      :photos="shownPhotos"
      :index="lightboxIndex"
      @navigate="lightboxIndex = $event"
      @close="lightboxIndex = null"
    />

    <Toast :toasts="toast.toasts.value" @dismiss="toast.dismiss" />
  </div>
</template>

<style scoped>
.workbench {
  display: grid;
  grid-template-columns: var(--sidebar-width) minmax(0, 1fr);
  height: 100%;
  min-height: 0;
}

.workbench-sidebar {
  display: flex;
  flex-direction: column;
  overflow: hidden;
  min-height: 0;
  border-right: var(--border-width) solid var(--color-border);
}

/* 池与组列表占满剩余高度，标签面板按自身内容高度固定在底部 */
.sidebar-pools {
  display: flex;
  flex: 1 1 0;
  flex-direction: column;
  min-height: 0;
}

/* 覆盖组列表根节点的 height: 100%，改用 flex 分配高度，避免百分比在嵌套弹性盒里失效 */
.sidebar-pools :deep(.group-list) {
  flex: 1 1 0;
  height: auto;
  min-height: 0;
}

.workbench-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
}

.pool-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-2);
  min-height: var(--header-height);
  padding: var(--space-1) var(--space-3);
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.pool-title {
  font-family: var(--font-mono);
  font-size: var(--font-size);
  font-weight: 600;
}

/* 标签名是中文，等宽字体对它无意义，退回正文字体 */
.pool-title--plain {
  font-family: var(--font-ui);
}

.grid-wrap {
  flex: 1;
  min-height: 0;
  overflow: auto;
}

.grid-status {
  padding: var(--space-4);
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
</style>
