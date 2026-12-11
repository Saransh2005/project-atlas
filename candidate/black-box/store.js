/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Works in both Node.js (reading/writing `handover.json` on disk) and the
 * browser 3D dashboard (fetching `handover.json` / `handover.md` without Node `fs` imports).
 */

// Step 1: Detect Node.js vs browser and lazily import Node fs/path/url so browser builds stay clean
const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);

let nodeHelpersPromise = null;
async function getNodeHelpers() {
  if (!isNode) return null;
  if (!nodeHelpersPromise) {
    nodeHelpersPromise = (async () => {
      const modFs = await import(/* @vite-ignore */ `${'node:'}fs`);
      const modPath = await import(/* @vite-ignore */ `${'node:'}path`);
      const modUrl = await import(/* @vite-ignore */ `${'node:'}url`);
      const dir = modPath.dirname(modUrl.fileURLToPath(import.meta.url));
      return {
        fs: modFs,
        jsonPath: modPath.join(dir, 'handover.json'),
        mdPath: modPath.join(dir, 'handover.md'),
      };
    })();
  }
  return nodeHelpersPromise;
}

const BROWSER_STORAGE_KEY = 'atlas_black_box_custom_entries';

// Step 2: Expose Black Box status metadata and default store schema
export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  briefingPath: 'candidate/black-box/handover.md',
  message: 'Persistent Black Box handover active with verified facts, debunked claims, and shift-record citations.',
};

function emptyStore() {
  return {
    schemaVersion: '1.0.0',
    workcell: 'ATLAS-6R Cell 04',
    verifiedFacts: [],
    debunkedClaims: [],
    workcellChanges: [],
    keyFiles: [],
    nextActions: [],
    customEntries: [],
  };
}

// Step 3: Persistent storage readers/writers (disk handover.json in Node; fetch + localStorage in browser)
async function readStore() {
  if (isNode) {
    // 3a. Node runtime reads directly from candidate/black-box/handover.json
    const h = await getNodeHelpers();
    if (!h.fs.existsSync(h.jsonPath)) return emptyStore();
    return JSON.parse(h.fs.readFileSync(h.jsonPath, 'utf8'));
  }

  // 3b. Browser runtime fetches static handover.json and overlays localStorage custom entries
  let data = emptyStore();
  try {
    const res = await fetch(new URL('./handover.json', import.meta.url).href);
    if (res.ok) data = await res.json();
  } catch {
    // fallback to emptyStore
  }
  try {
    const rawCustom = globalThis.localStorage?.getItem(BROWSER_STORAGE_KEY);
    if (rawCustom) {
      const parsed = JSON.parse(rawCustom);
      if (Array.isArray(parsed)) data.customEntries = parsed;
    }
  } catch {
    // ignore storage access errors
  }
  return data;
}

async function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  if (isNode) {
    const h = await getNodeHelpers();
    h.fs.writeFileSync(h.jsonPath, JSON.stringify(data, null, 2) + '\n', 'utf8');
    return;
  }
  try {
    globalThis.localStorage?.setItem(BROWSER_STORAGE_KEY, JSON.stringify(data.customEntries || []));
  } catch {
    // ignore storage errors
  }
}

/**
 * Save a contextual engineering record persistently.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  // Step 4: Validate, stamp with id/timestamp, append, and persist custom entry to disk/storage
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'saveEntry requires an object.' };
  }
  const store = await readStore();
  if (!Array.isArray(store.customEntries)) {
    store.customEntries = [];
  }
  const record = {
    id: entry.id || `CUSTOM-${store.customEntries.length + 1}`,
    timestamp: entry.timestamp || new Date().toISOString(),
    ...entry,
  };
  store.customEntries.push(record);
  await writeStore(store);
  return { ok: true, implemented: true, entry: record };
}

/**
 * List all stored engineering context entries (verified facts, debunked claims, and custom entries).
 */
export async function listEntries() {
  // Step 5a: Merge verified facts, debunked claims, and custom entries with category tags
  const store = await readStore();
  const entries = [
    ...(store.verifiedFacts || []).map((f) => ({ category: 'verified_fact', ...f })),
    ...(store.debunkedClaims || []).map((d) => ({ category: 'debunked_claim', ...d })),
    ...(store.customEntries || []).map((c) => ({ category: 'custom_entry', ...c })),
  ];
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Query relevant context entries by keyword, status, or file/record citation.
 * @param {{ keyword?: string, status?: string, category?: string }} [query]
 */
export async function queryEntries(query = {}) {
  // Step 5b: Filter combined entries by optional status, category, and case-insensitive keyword
  const { entries } = await listEntries();
  const kw = typeof query.keyword === 'string' ? query.keyword.toLowerCase().trim() : '';
  const status = typeof query.status === 'string' ? query.status.toLowerCase().trim() : '';
  const category = typeof query.category === 'string' ? query.category.toLowerCase().trim() : '';

  const matched = entries.filter((item) => {
    if (status && String(item.status || '').toLowerCase() !== status) return false;
    if (category && String(item.category || '').toLowerCase() !== category) return false;
    if (kw && !JSON.stringify(item).toLowerCase().includes(kw)) return false;
    return true;
  });

  return {
    ok: true,
    implemented: true,
    count: matched.length,
    entries: matched,
  };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  // Step 6: Load handover.json and handover.md briefing into a single payload for fresh AI/engineer sessions
  const store = await readStore();
  let markdown = '';
  if (isNode) {
    const h = await getNodeHelpers();
    markdown = h.fs.existsSync(h.mdPath) ? h.fs.readFileSync(h.mdPath, 'utf8') : '';
  } else {
    try {
      const res = await fetch(new URL('./handover.md', import.meta.url).href);
      if (res.ok) markdown = await res.text();
    } catch {
      // ignore
    }
  }
  return {
    ok: true,
    implemented: true,
    workcell: store.workcell,
    updatedAt: store.updatedAt,
    verifiedFacts: store.verifiedFacts || [],
    debunkedClaims: store.debunkedClaims || [],
    workcellChanges: store.workcellChanges || [],
    keyFiles: store.keyFiles || [],
    nextActions: store.nextActions || [],
    briefingMarkdown: markdown,
  };
}
