// Zero-build frontend. Talks to the FastAPI backend over HTTP only (see contracts/openapi.json).
const API = new URLSearchParams(location.search).get('api') || 'http://localhost:8000';
const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  'a dog on the beach', 'a man riding a wave on a surfboard', 'a plate of pasta',
  'a red double decker bus', 'children playing baseball', 'a cat sleeping on a sofa',
  'a snowy mountain with skiers', 'a pizza with vegetables',
];

const state = { method: 'clip', query: '', imageId: null, offset: 0, nextOffset: null, indexVersion: null, seq: 0 };

class ApiError extends Error {}

async function call(path, init = {}) {
  let res;
  try {
    res = await fetch(new URL(path, API), {
      ...init,
      headers: { Accept: 'application/json', ...(init.body ? { 'Content-Type': 'application/json' } : {}) },
    });
  } catch {
    throw new ApiError(`Không kết nối được backend tại ${API}. Hãy chạy backend trước.`);
  }
  const payload = await res.json().catch(() => null);
  if (!res.ok || !payload?.success) {
    const msg = payload?.message;
    throw new ApiError(Array.isArray(msg) ? msg.join('; ') : `Lỗi ${res.status}`);
  }
  return payload.data;
}

const media = (path) => new URL(path, API).href;
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

async function checkHealth() {
  const el = $('status');
  try {
    const h = await call('/health');
    const ok = h.ready;
    el.className = `status ${ok ? 'ok' : 'bad'}`;
    el.querySelector('span').textContent = ok ? `Backend sẵn sàng · ${h.mode}` : 'Backend chưa sẵn sàng';
    return h;
  } catch {
    el.className = 'status bad';
    el.querySelector('span').textContent = 'Backend offline';
  }
}

function showError(message) {
  const el = $('error');
  el.hidden = !message;
  el.textContent = message || '';
}

function skeletons(n = 8) {
  $('grid').innerHTML = Array.from({ length: n }, (_, i) =>
    `<div class="skeleton"></div>`).join('');
}

function renderCards(results, append) {
  const html = results.map((r, i) => {
    const img = r.image;
    const score = state.method === 'clip' ? `${(r.score * 100).toFixed(1)}%` : r.score.toFixed(2);
    return `<article class="card" data-id="${esc(img.id)}" style="animation-delay:${i * 25}ms">
      <img loading="lazy" src="${esc(media(img.thumbnail_url || img.image_url))}" alt="${esc(img.captions[0]?.text || img.id)}"
           width="${img.width}" height="${img.height}">
      <span class="rank">#${r.rank}</span><span class="score">${score}</span>
      <div class="cap">${esc(img.captions[0]?.text || '')}</div>
    </article>`;
  }).join('');
  if (append) $('grid').insertAdjacentHTML('beforeend', html);
  else $('grid').innerHTML = html;
  results.forEach((r) => cache.set(r.image.id, r.image));
}

const cache = new Map();

function renderMeta(data, label) {
  const el = $('meta');
  el.hidden = false;
  el.innerHTML = `${label} <span class="tag">${data.method.toUpperCase()}</span>
    <span>${data.total} kết quả</span><span class="tag">index ${esc(data.index_version)}</span>`;
}

async function run({ append = false } = {}) {
  const seq = ++state.seq;
  const btn = $('go');
  btn.disabled = true;
  showError('');
  if (!append) {
    state.offset = 0;
    skeletons();
    $('more-wrap').hidden = true;
  }
  const topK = Number($('topk').value);
  const limit = Math.min(topK, 24);
  const offset = append ? state.nextOffset : 0;
  const minSim = Number($('minsim').value);
  try {
    let data;
    if (state.imageId) {
      const q = new URLSearchParams({ top_k: topK, offset, limit });
      if (state.method === 'clip' && minSim > 0) q.set('min_similarity', minSim);
      data = await call(`/images/${encodeURIComponent(state.imageId)}/similar?${q}`);
    } else {
      const body = { query: state.query, method: state.method, top_k: topK, offset, limit };
      if (state.method === 'clip' && minSim > 0) body.min_similarity = minSim;
      data = await call('/search', { method: 'POST', body: JSON.stringify(body) });
    }
    if (seq !== state.seq) return; // a newer search superseded this one
    if (state.indexVersion && state.indexVersion !== data.index_version && append) {
      return run(); // index changed: reset results
    }
    state.indexVersion = data.index_version;
    renderCards(data.results, append);
    if (!append && !data.results.length) {
      $('grid').innerHTML = '<div class="empty">Không có ảnh nào phù hợp. Thử mô tả khác hoặc giảm độ tương đồng tối thiểu.</div>';
    }
    renderMeta(data, state.imageId ? `Ảnh tương tự <b>${esc(state.imageId)}</b>` : `Kết quả cho “<b>${esc(state.query)}</b>”`);
    state.nextOffset = data.next_offset;
    $('more-wrap').hidden = !data.has_more;
    $('hero').classList.add('compact');
  } catch (e) {
    if (seq !== state.seq) return;
    $('grid').innerHTML = '';
    showError(e.message);
  } finally {
    if (seq === state.seq) btn.disabled = false;
  }
}

function search(query) {
  state.query = query.trim();
  state.imageId = null;
  if (!state.query) return;
  $('query').value = state.query;
  run();
}

function openModal(id) {
  const img = cache.get(id);
  if (!img) return;
  $('m-img').src = media(img.image_url);
  $('m-id').textContent = img.id;
  $('m-sub').textContent = `${img.dataset} · ${img.split} · ${img.width}×${img.height}`;
  $('m-caps').innerHTML = img.captions.map((c) => `<li>${esc(c.text.trim())}</li>`).join('');
  $('m-similar').onclick = () => {
    closeModal();
    state.imageId = id;
    state.method = 'clip'; // similar-image search is embedding based
    syncMethod();
    window.scrollTo({ top: 0, behavior: 'smooth' });
    run();
  };
  $('modal').hidden = false;
}
const closeModal = () => { $('modal').hidden = true; $('m-img').removeAttribute('src'); };

function syncMethod() {
  document.querySelectorAll('#method button').forEach((b) => b.classList.toggle('on', b.dataset.v === state.method));
  $('sim-wrap').style.display = state.method === 'clip' ? '' : 'none';
}

// --- wiring ---
$('chips').innerHTML = EXAMPLES.map((q) => `<button type="button">${esc(q)}</button>`).join('');
$('chips').addEventListener('click', (e) => e.target.matches('button') && search(e.target.textContent));
$('search-form').addEventListener('submit', (e) => { e.preventDefault(); search($('query').value); });
$('method').addEventListener('click', (e) => {
  if (!e.target.dataset.v) return;
  state.method = e.target.dataset.v;
  syncMethod();
  if (state.query && !state.imageId) run();
});
$('minsim').addEventListener('input', (e) => {
  const v = Number(e.target.value);
  $('minsim-out').textContent = v ? v.toFixed(2) : 'tắt';
});
$('minsim').addEventListener('change', () => (state.query || state.imageId) && run());
$('topk').addEventListener('change', () => (state.query || state.imageId) && run());
$('more').addEventListener('click', () => run({ append: true }));
$('grid').addEventListener('click', (e) => {
  const card = e.target.closest('.card');
  if (card) openModal(card.dataset.id);
});
$('close').addEventListener('click', closeModal);
$('modal').addEventListener('click', (e) => e.target === $('modal') && closeModal());
document.addEventListener('keydown', (e) => e.key === 'Escape' && closeModal());

syncMethod();
const initialQuery = new URLSearchParams(location.search).get('q');
if (initialQuery) search(initialQuery);
checkHealth();
setInterval(checkHealth, 15000);
