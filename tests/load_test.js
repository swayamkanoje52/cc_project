// Tiny load test using autocannon: `node tests/load_test.js`
// Install dev dep at repo root: npm i -D autocannon
const autocannon = require('autocannon');

const url = process.env.API_BASE || 'https://<api-id>.execute-api.us-east-1.amazonaws.com';

const instance = autocannon({
  url: `${url}/v1/predict/sentiment`,
  method: 'POST',
  connections: 10,
  duration: 20,
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify({ text: 'I love this project!', explain: false }),
});

autocannon.track(instance);
