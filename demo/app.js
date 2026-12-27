import { explain, parseCsv, predict, prepare } from './model.js';

const TEXT = {
  ar: {
    page: 'مخطط الاحتفاظ بالعملاء', other: 'English', name: 'مخطط الاحتفاظ بالعملاء', navProof: 'دقة النموذج', navCode: 'الكود',
    title: 'اعرف مين من عملائك بيتركك، قبل ما يروح', lead: 'ارفع ملف عملائك، ويطلع لك مين يتواصل معه فريقك، وليش ناوي يغادر، وكم يوفّر عليك. الملف ما يطلع من جهازك.',
    choose: 'ارفع ملف العملاء (CSV)', trySample: 'جرّب على 300 عميل', template: 'حمّل ملف نموذجي',
    verdict: (n, all, net) => ['تواصل مع ', `${n} عميل`, ` من أصل ${all}. الصافي المتوقع `, ltr(`$${net}`), ' بعد تكلفة التواصل.'],
    nobody: 'بهذي الأرقام، ما فيه عميل يستاهل تكلفة التواصل. جرّب تقلل التكلفة أو ترفع نسبة النجاح.',
    cost: 'تكلفة التواصل والعرض لكل عميل', success: 'نسبة اللي يقتنعون بالبقاء', horizon: 'كم شهر يبقى العميل إذا اقتنع', month: (n) => `${n} شهر`,
    listTitle: 'مين تتواصل معه أول', download: 'حمّل القائمة', customer: 'العميل', risk: 'خطر المغادرة', why: 'أهم الأسباب', bill: 'الفاتورة الشهرية', gain: 'العائد المتوقع',
    shown: (n, all) => `تشوف أول ${n} من ${all} في القائمة. القائمة الكاملة في الملف.`, row: 'عميل', detailWhy: 'وش يرفع خطره', detailWhat: 'لو تغيّر شي واحد',
    noChange: 'ما فيه تغيير واحد من اللي جربناه يقلل الخطر.', detailNote: 'هذي ردة فعل النموذج، وليست ضمانًا إن العميل بيبقى.', months: (n) => `عميل من ${n} شهر`,
    reasons: { contract: 'عقد شهري', payment: 'طريقة الدفع', internet: 'نوع الإنترنت', protection: 'بدون خدمات حماية أو دعم', price: 'قيمة الفاتورة', streaming: 'خدمات البث', phone: 'خدمات الهاتف', household: 'بيانات الأسرة', contractOther: 'نوع العقد', protectionOther: 'خدمات الحماية والدعم' },
    changes: { year: 'عقد سنة', two: 'عقد سنتين', card: 'دفع تلقائي بالبطاقة', security: 'إضافة أمان الإنترنت', support: 'إضافة الدعم الفني' },
    proofTitle: 'هل تقدر تثق بالأرقام؟', proofSub: 'اختبرنا النموذج على 1,409 عميل ما شافهم أبدًا أثناء التدريب.',
    fact1: 'غادر 374 عميلًا فعلًا، والنموذج توقع 375. فنسبة الخطر قريبة من الواقع.', fact2: 'من كل اللي غادروا كانوا ضمن الـ20% الأعلى خطرًا.', fact3: 'ROC AUC، قدرته على ترتيب من يغادر فوق من يبقى. 0.5 تخمين و1 كامل.',
    proofNote: 'النموذج تدرّب على بيانات عامة لشركة اتصالات (Telco Customer Churn)، بدون تواريخ. قبل استخدامه في شركتك لازم يتدرب على بيانات عملائك. تكلفة التواصل ونسبة النجاح ومدة البقاء أرقام تختارها أنت، والنموذج ما قاسها.',
    privacy: 'كل الحسابات تتم في متصفحك. الملف ما يُرفع لأي مكان.', by: 'تصميم وتطوير',
    missing: (c) => `الملف ناقصه أعمدة: ${c}. حمّل الملف النموذجي وشوف الشكل المطلوب.`, empty: 'الملف ما فيه عملاء.', unread: 'ما قدرت أقرأ الملف. تأكد إنه بصيغة CSV.',
    skipped: (n, s) => `تجاوزت ${n} صف فيه قيم غير معروفة. مثال: الصف ${s.row}، العمود ${s.column}، القيمة "${s.value}".`, failed: 'ما قدرت أحمّل النموذج. حدّث الصفحة وجرّب مرة ثانية.',
  },
  en: {
    page: 'Customer Retention Planner', other: 'العربية', name: 'Customer Retention Planner', navProof: 'Accuracy', navCode: 'Code',
    title: 'See which customers are about to leave, before they do', lead: 'Upload your customer file to see who your team should contact, why each one may leave, and what it is worth. The file never leaves your device.',
    choose: 'Upload customers (CSV)', trySample: 'Try it on 300 customers', template: 'Download an example file',
    verdict: (n, all, net) => ['Contact ', `${n} customers`, ` out of ${all}. Expected net gain `, ltr(`$${net}`), ' after the cost of contacting them.'],
    nobody: 'With these numbers, no customer is worth the cost of contact. Try a lower cost or a higher success rate.',
    cost: 'Cost of contact and offer, per customer', success: 'Share who agree to stay', horizon: 'Months a customer stays if they agree', month: (n) => `${n} months`,
    listTitle: 'Who to contact first', download: 'Download the list', customer: 'Customer', risk: 'Risk of leaving', why: 'Main reasons', bill: 'Monthly bill', gain: 'Expected gain',
    shown: (n, all) => `Showing the first ${n} of ${all} on the list. The file has all of them.`, row: 'Customer', detailWhy: 'What raises the risk', detailWhat: 'If one thing changed',
    noChange: 'None of the single changes tried lowers the risk.', detailNote: 'This is how the model reacts, not a promise that the customer would stay.', months: (n) => `Customer for ${n} months`,
    reasons: { contract: 'Monthly contract', payment: 'Payment method', internet: 'Type of internet', protection: 'No protection or support services', price: 'Size of the bill', streaming: 'Streaming services', phone: 'Phone services', household: 'Household', contractOther: 'Type of contract', protectionOther: 'Protection and support services' },
    changes: { year: 'One-year contract', two: 'Two-year contract', card: 'Automatic card payment', security: 'Add online security', support: 'Add tech support' },
    proofTitle: 'Can you trust the numbers?', proofSub: 'The model was tested on 1,409 customers it never saw in training.',
    fact1: '374 customers really left and the model expected 375, so the risk percentages are realistic.', fact2: 'of everyone who left was in the 20% with the highest risk.', fact3: 'ROC AUC: how well it ranks those who leave above those who stay. 0.5 is guessing and 1 is perfect.',
    proofNote: 'Trained on public data from a telecom company (Telco Customer Churn), without dates. Before using it in your company, it needs training on your own customers. The cost, success rate and months are numbers you choose; the model did not measure them.',
    privacy: 'Everything runs in your browser. The file is not uploaded anywhere.', by: 'Designed and built by',
    missing: (c) => `The file is missing columns: ${c}. Download the example file to see the format.`, empty: 'The file has no customers.', unread: 'The file could not be read. Check that it is a CSV file.',
    skipped: (n, s) => `Skipped ${n} rows with unknown values. Example: row ${s.row}, column ${s.column}, value "${s.value}".`, failed: 'The model could not be loaded. Reload the page and try again.',
  },
};
const SHOWN = 25;
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => { const node = Object.assign(document.createElement(tag), props); node.append(...children); return node; };
const money = (n) => Math.round(n).toLocaleString('en-US');
const ltr = (text) => `\u2066${text}\u2069`; // keeps signs and symbols in place inside Arabic text
const percent = (p) => `${Math.round(p * 100)}%`;
let lang = 'ar', model, customers = [], plan = [], opened = null, notice = null;

const ADDONS = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport'];
function reasonText(group, c) {
  const t = TEXT[lang];
  if (group === 'tenure') return t.months(c.tenure);
  if (group === 'contract' && c.Contract !== 'Month-to-month') return t.reasons.contractOther;
  if (group === 'protection' && ADDONS.some((a) => c[a] === 'Yes')) return t.reasons.protectionOther;
  return t.reasons[group];
}
const reasonsOf = (c) => (c.reasons ??= explain(model, c.data).filter((r) => r.effect >= 0.02 && r.group !== 'household'));
function changesOf(c) {
  const d = c.data;
  const options = { year: { Contract: 'One year' }, two: { Contract: 'Two year' }, card: { PaymentMethod: 'Credit card (automatic)' }, security: { OnlineSecurity: 'Yes' }, support: { TechSupport: 'Yes' } };
  if (d.Contract !== 'Month-to-month') delete options.year;
  if (d.InternetService === 'No') { delete options.security; delete options.support; }
  return Object.entries(options).filter(([, change]) => Object.entries(change).some(([k, v]) => d[k] !== v))
    .map(([name, change]) => [name, predict(model, { ...d, ...change })]).filter(([, p]) => Math.round(p * 100) < Math.round(c.risk * 100)).sort((a, b) => a[1] - b[1]);
}
function detail(c) {
  const t = TEXT[lang];
  const line = (name, value) => el('li', {}, el('span', { textContent: name }), el('b', { textContent: value }));
  const changes = changesOf(c);
  return el('tr', { className: 'detail' }, el('td', { colSpan: 5 }, el('div', { className: 'two' },
    el('div', {}, el('h3', { textContent: t.detailWhy }), el('ul', {}, ...reasonsOf(c).slice(0, 5).map((r) => line(reasonText(r.group, c.data), ltr(`+${Math.round(r.effect * 100)}%`))))),
    el('div', {}, el('h3', { textContent: t.detailWhat }), el('ul', {}, ...(changes.length ? changes.map(([name, p]) => line(t.changes[name], `${percent(c.risk)} ${lang === 'ar' ? '←' : '→'} ${percent(p)}`)) : [line(t.noChange, '')])), el('p', { className: 'note', textContent: t.detailNote })))));
}
function render() {
  const t = TEXT[lang];
  const f = $('knobs').elements;
  const cost = +f.cost.value, success = f.success.value / 100, horizon = +f.horizon.value;
  $('costOut').textContent = ltr(`$${cost}`); $('successOut').textContent = percent(success); $('horizonOut').textContent = t.month(horizon);
  // Expected gain: chance they leave x chance the offer works x what they would pay, minus the cost.
  plan = customers.map((c) => { c.gain = c.risk * success * horizon * c.data.MonthlyCharges - cost; return c; }).filter((c) => c.gain > 0).sort((a, b) => b.gain - a.gain);
  const net = plan.reduce((sum, c) => sum + c.gain, 0);
  $('verdict').replaceChildren(...(plan.length ? t.verdict(plan.length, customers.length.toLocaleString('en-US'), money(net)).map((part, i) => (i % 2 ? el('b', { textContent: part }) : part)) : [t.nobody]));
  $('download').hidden = !plan.length;
  $('rows').replaceChildren(...plan.slice(0, SHOWN).flatMap((c) => {
    const row = el('tr', { className: opened === c ? 'open' : '' },
      el('td', {}, el('button', { type: 'button', ariaExpanded: String(opened === c), onclick: () => { opened = opened === c ? null : c; render(); } }, el('bdi', { textContent: c.id || `${t.row} ${c.position}` }))),
      el('td', {}, (() => { const bar = el('div', { className: 'risk' }, el('span', { textContent: percent(c.risk) }), el('i')); bar.style.setProperty('--p', percent(c.risk)); return bar; })()),
      el('td', { className: 'why', textContent: reasonsOf(c).slice(0, 2).map((r) => reasonText(r.group, c.data)).join(lang === 'ar' ? '، ' : ', ') }),
      el('td', { className: 'num bill', textContent: ltr(`$${c.data.MonthlyCharges.toFixed(2)}`) }), el('td', { className: 'num', textContent: ltr(`$${money(c.gain)}`) }));
    return opened === c ? [row, detail(c)] : [row];
  }));
  $('shown').textContent = plan.length > SHOWN ? t.shown(SHOWN, plan.length.toLocaleString('en-US')) : '';
}
function say(make) { notice = make; $('message').hidden = !make; $('message').textContent = make ? make(TEXT[lang]) : ''; }
function use(text, scroll = true) {
  let rows;
  try { rows = parseCsv(text); } catch { say((t) => t.unread); return; }
  const checked = prepare(model, rows);
  if (!rows.length) { say((t) => t.empty); return; }
  if (checked.missing.length) { say((t) => t.missing(checked.missing.join(', '))); return; }
  if (!checked.customers.length) { say((t) => t.skipped(checked.skipped.length, checked.skipped[0])); return; }
  say(checked.skipped.length ? (t) => t.skipped(checked.skipped.length, checked.skipped[0]) : null);
  customers = checked.customers.map((data, i) => ({ data, id: data.customerID, position: i + 1, risk: predict(model, data) }));
  opened = null;
  render();
  if (scroll) $('board').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
async function read(file) { try { use(await file.text()); } catch { say((t) => t.unread); } }
function download() {
  const t = TEXT[lang];
  // A leading = + - or @ would run as a formula when the file is opened in a spreadsheet.
  const cell = (v) => `"${String(v).replace(/^[=+\-@\t\r]/, "'$&").replaceAll('"', '""')}"`;
  const lines = [[t.customer, t.risk, t.why, t.bill, t.gain], ...plan.map((c, i) => [c.id || c.position, percent(c.risk), i < 1000 ? reasonsOf(c).slice(0, 3).map((r) => reasonText(r.group, c.data)).join(' | ') : '', c.data.MonthlyCharges, Math.round(c.gain)])];
  const url = URL.createObjectURL(new Blob([`\uFEFF${lines.map((l) => l.map(cell).join(',')).join('\r\n')}`], { type: 'text/csv' }));
  el('a', { href: url, download: 'customers-to-contact.csv' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function setLanguage(next) {
  lang = next;
  const t = TEXT[lang];
  Object.assign(document.documentElement, { lang, dir: lang === 'ar' ? 'rtl' : 'ltr' });
  document.title = t.page;
  for (const node of document.querySelectorAll('[data-t]')) node.textContent = t[node.dataset.t];
  $('lang').textContent = t.other;
  if (notice) say(notice);
  if (model) render();
}
$('choose').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => { if ($('file').files[0]) read($('file').files[0]); $('file').value = ''; });
$('trySample').addEventListener('click', async () => use(await (await fetch('sample.csv')).text()));
$('knobs').addEventListener('input', render);
$('download').addEventListener('click', download);
$('lang').addEventListener('click', () => setLanguage(lang === 'ar' ? 'en' : 'ar'));
for (const type of ['dragover', 'dragleave', 'drop']) document.addEventListener(type, (event) => {
  event.preventDefault();
  $('top').classList.toggle('drop', type === 'dragover');
  if (type === 'drop' && event.dataTransfer.files[0]) read(event.dataTransfer.files[0]);
});
setLanguage('ar');
try {
  const get = async (file) => { const r = await fetch(file); if (!r.ok) throw new Error(r.status); return r; };
  const [m, sample] = await Promise.all([get('model.json').then((r) => r.json()), get('sample.csv').then((r) => r.text())]);
  model = m;
  use(sample, false);
} catch (error) { console.error(error); say((t) => t.failed); }
