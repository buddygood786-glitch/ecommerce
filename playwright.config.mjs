import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir:'tests/browser', fullyParallel:false, workers:1, timeout:300000,
  expect:{ timeout:15000 }, reporter:'list', outputDir:'.run/browser-results',
  use:{ baseURL:'http://localhost:5173', headless:true, channel:'chrome', screenshot:'only-on-failure', trace:'retain-on-failure' },
});
