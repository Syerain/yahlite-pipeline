// 与 docs/api-contract.md 逐字段对应，字段名与可空性不得自行放宽

// 卡片顶部的标签摘要，后端已排除实验性标签并做父标签抑制
export type PhotoTag = {
  label: string
  score: number
}

export type Photo = {
  uid: string
  file: string
  thumb: string
  faces: number
  score: number | null
  w: number | null
  h: number | null
  // 至多 3 条；旧后端可能缺该字段，读取方按空数组兜底
  top_tags: PhotoTag[]
}

export type Group = {
  id: number
  name: string
  faces: number
  reviewed: boolean
  preview: string
}

export type Stats = {
  photos: number
  grouped: number
  noise: number
  solo: number
  nonperson: number
  reviewed: number
}

export type StateResponse = {
  groups: Group[]
  stats: Stats
}

// 池参数：三个固定池或组编号的十进制字符串
export type Pool = 'noise' | 'solo' | 'nonperson' | number

export type PhotosResponse = {
  photos: Photo[]
  total: number
  page: number
}

export type MoveTarget = 'noise' | 'solo' | number

export type MoveResponse = {
  ok: true
  moved: number
}

export type NewGroupResponse = {
  ok: true
  id: number
  name: string
}

export type OkResponse = {
  ok: true
}

export type SplitNewGroup = {
  id: number
  name: string
  faces: number
}

export type SplitResponse = {
  ok: boolean
  error?: string
  new_groups?: SplitNewGroup[]
  residual?: number
  total_faces?: number
}

export type Recommendation = {
  id: number
  name: string
  sim: number
}

export type RecommendResponse = {
  recs: Recommendation[]
}

// 机械分拣视图：GET /api/sort_state 的只读快照，groups 仅含已核查组
export type SortGroup = {
  id: number
  name: string
  members: number
  preview: string
}

export type SortStateResponse = {
  // 不含照片明细: 噪声照片由 /api/photos?pool=noise&page=N 分页获取
  noise_total: number
  groups: SortGroup[]
}

// POST /api/triage_suggest
export type SuggestionVia = 'face' | 'scene'

export type TriageSuggestion = {
  uid: string
  file: string
  gid: number
  gname: string
  score: number
  via: SuggestionVia
}

export type TriageSuggestResponse = {
  suggestions: TriageSuggestion[]
}

// POST /api/subdivide
export type SubdivideProposal = {
  face_ids: number[]
  uids: string[]
  n_faces: number
  n_photos: number
  thumbs: string[]
}

export type SubdivideResponse = {
  proposals: SubdivideProposal[]
  noise_faces: number
}

// POST /api/accept_subgroups
export type AcceptSubgroupsResponse = {
  ok: true
  created: SplitNewGroup[]
}

// 标签条目；tags 按 id 升序返回，grp 取值为 内容、风格、构图、主观
export type Tag = {
  id: number
  label: string
  grp: string
  kind: string
  experimental: boolean
  parent_key: string | null
  hits: number
  total: number
}

export type TagsStats = {
  tags: number
  photos: number
  tagged: number
}

export type TagsResponse = {
  tags: Tag[]
  stats: TagsStats
}

// 标签筛选结果：score 是该照片在查询标签上的分数，覆盖 Photo 原有的人物分含义
export type TagPhoto = Photo & { score: number }

export type TagPhotosResponse = {
  photos: TagPhoto[]
  total: number
  page: number
  tag: { id: number; label: string }
}
