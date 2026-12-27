// Runs the exported scikit-learn gradient boosting model.
export function predict(model, customer) {
  const features = model.numeric.map(({ name, mean, scale }) => (Number(customer[name]) - mean) / scale);
  for (const { name, values } of model.categorical) {
    for (const value of values) features.push(String(customer[name]) === value ? 1 : 0);
  }
  let score = model.baseline;
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length > 1) node = tree[features[node[0]] <= node[1] ? node[2] : node[3]];
    score += node[0];
  }
  return 1 / (1 + Math.exp(-score));
}

// Columns that change together are explained together.
export const GROUPS = {
  tenure: ['tenure', 'TotalCharges'], contract: ['Contract'], payment: ['PaymentMethod', 'PaperlessBilling'], internet: ['InternetService'],
  protection: ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport'], price: ['MonthlyCharges'],
  streaming: ['StreamingTV', 'StreamingMovies'], phone: ['PhoneService', 'MultipleLines'], household: ['gender', 'SeniorCitizen', 'Partner', 'Dependents'],
};
// How much each group adds to this customer's risk: the score now, minus the average score when
// the group's columns are taken from other customers.
export function explain(model, customer) {
  const risk = predict(model, customer);
  return Object.entries(GROUPS).map(([group, columns]) => {
    const others = model.background.map((other) => predict(model, { ...customer, ...Object.fromEntries(columns.map((c) => [c, other[c]])) }));
    return { group, effect: risk - others.reduce((a, b) => a + b, 0) / others.length };
  }).sort((a, b) => b.effect - a.effect);
}

// A small CSV reader: quoted fields, commas or semicolons, any line ending.
export function parseCsv(text) {
  const source = text.replace(/^\uFEFF/, '');
  const separator = (source.split(/\r?\n/, 1)[0].match(/;/g) || []).length > (source.split(/\r?\n/, 1)[0].match(/,/g) || []).length ? ';' : ',';
  const rows = [[]];
  let field = '', quoted = false;
  for (let i = 0; i < source.length; i += 1) {
    const c = source[i];
    if (quoted) {
      if (c === '"' && source[i + 1] === '"') { field += '"'; i += 1; } else if (c === '"') quoted = false; else field += c;
    } else if (c === '"') quoted = true;
    else if (c === separator) { rows.at(-1).push(field); field = ''; } else if (c === '\n' || c === '\r') {
      if (c === '\r' && source[i + 1] === '\n') i += 1;
      rows.at(-1).push(field); field = ''; rows.push([]);
    } else field += c;
  }
  rows.at(-1).push(field);
  const [head, ...body] = rows.filter((r) => r.some((v) => v.trim()));
  if (!head) return [];
  return body.map((r) => Object.fromEntries(head.map((name, i) => [name.trim(), (r[i] ?? '').trim()])));
}

// Check the columns and values, and return the customers the model can score.
export function prepare(model, rows) {
  const needed = [...model.numeric.map((c) => c.name), ...model.categorical.map((c) => c.name)];
  const missing = rows.length ? needed.filter((name) => !(name in rows[0])) : needed;
  if (missing.length) return { customers: [], missing, skipped: [] };
  const customers = [], skipped = [];
  rows.forEach((row, i) => {
    const customer = { ...row };
    // TotalCharges is blank for customers who have not been billed yet.
    const badNumber = model.numeric.find(({ name }) => {
      customer[name] = row[name] === '' && name === 'TotalCharges' ? 0 : Number(row[name]);
      return row[name] === '' && name !== 'TotalCharges' || !Number.isFinite(customer[name]) || customer[name] < 0;
    });
    const badValue = model.categorical.find(({ name, values }) => !values.includes(row[name]));
    if (badNumber || badValue) skipped.push({ row: i + 2, column: (badNumber || badValue).name, value: row[(badNumber || badValue).name] });
    else customers.push(customer);
  });
  return { customers, missing: [], skipped };
}
