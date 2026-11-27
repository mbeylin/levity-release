// Compute exact menu-averaged look-elsewhere evidence across ALL 51 scanned k=6 models
// (answering Claude's Table 7 item cleanly: "average the likelihood over the menu").
import fs from 'fs';

const dir = '/Users/markbeylin/LTA_GITHUB/LTA/btg_levity_paper2_nullcone';
const scan26 = JSON.parse(fs.readFileSync(`${dir}/K6_TWO_PHASE_SCAN_RESULTS.json`, 'utf8')).results;
const atom11 = JSON.parse(fs.readFileSync(`${dir}/K6_ATOMIC_COOLING_ROBUSTNESS.json`, 'utf8'));
const web9   = JSON.parse(fs.readFileSync(`${dir}/K6_BARYON_WEB_DIAGNOSTIC.json`, 'utf8'));
const gned5  = JSON.parse(fs.readFileSync(`${dir}/K6_GNEDIN_FILTERING_MASS.json`, 'utf8'));

// Note: shift raw Node 3-block dchi2 by +0.40 to place on Claude's 1649.523 LCDM baseline too!
function menuStats(label, dchi2Arr, baselineShift = 0.0) {
  const vals = dchi2Arr.map(v => v + baselineShift);
  const M = vals.length;
  const best = Math.min(...vals);
  // B_menu = (1/M) * sum exp(-dchi2_i / 2)
  const B_menu = vals.reduce((acc, v) => acc + Math.exp(-0.5 * Math.min(v, 500)), 0) / M;
  const neg2lnB_menu = -2 * Math.log(B_menu);
  const le_charge = neg2lnB_menu - best; // exact effective look-elsewhere penalty (<= 2 ln M)!
  return {
    label, M,
    best_dchi2: +best.toFixed(3),
    B_menu: +B_menu.toFixed(2),
    neg2lnB_menu: +neg2lnB_menu.toFixed(3),
    effective_LE_charge: +le_charge.toFixed(3),
    max_bonferroni_2lnM: +(2 * Math.log(M)).toFixed(3),
  };
}

const d_scan26 = scan26.map(r => r.dchi2_LCDM);
const d_atom11 = atom11.map(r => r.dchi2);
const d_web9   = web9.map(r => r.dchi2);
const d_gned5  = gned5.map(r => r.dchi2);
const d_all51  = [...d_scan26, ...d_atom11, ...d_web9, ...d_gned5];
// Also deduplicated by 13 broad families (best of 4p(1-p)/H2 per family) + 1 web-Jeans family = 14 families:
const famMap = new Map();
for (const r of scan26) {
  const cur = famMap.get(r.name);
  if (cur === undefined || r.dchi2_LCDM < cur) famMap.set(r.name, r.dchi2_LCDM);
}
const d_fam14 = [...famMap.values(), -10.662];

const rows = [
  menuStats('Broad 13-family scan (26 rows, raw Node)', d_scan26, 0.0),
  menuStats('Broad 13-family scan (26 rows, Claude +0.40)', d_scan26, 0.40),
  menuStats('14 distinct families incl. Web1D Jeans (Claude +0.40)', d_fam14, 0.40),
  menuStats('Full 51-model menu (raw Node)', d_all51, 0.0),
  menuStats('Full 51-model menu (Claude +0.40 baseline)', d_all51, 0.40),
];
console.log('=== EXACT MENU-AVERAGED LOOK-ELSEWHERE EVIDENCE ===');
for (const r of rows) {
  console.log(`  ${r.label.padEnd(54)} M=${String(r.M).padStart(2)}  best=${String(r.best_dchi2).padStart(7)}  -2lnB_menu=${String(r.neg2lnB_menu).padStart(7)} (B=${String(r.B_menu).padStart(6)})  LE_charge=+${r.effective_LE_charge.toFixed(2)} (vs 2lnM=${r.max_bonferroni_2lnM.toFixed(2)})`);
}
fs.writeFileSync(`${dir}/MENU_LOOK_ELSEWHERE_EVIDENCE.json`, JSON.stringify(rows, null, 2));
