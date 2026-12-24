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

// Share of the test customers with a lower score, in percent.
export function rank(model, probability) {
  const above = model.percentiles.findIndex((score) => score > probability);
  return above === -1 ? 99 : Math.max(0, above - 1);
}
