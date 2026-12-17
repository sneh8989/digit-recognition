
const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
    testDir: "./tests/browser",

    testMatch: "**/*.spec.cjs",

    timeout: 30000,

    fullyParallel: false,

    workers: 1,

    retries: 0,

    reporter: "list",

    use: {
        baseURL: "http://127.0.0.1:8000",
        browserName: "chromium",
        headless: true,
        screenshot: "only-on-failure",
        trace: "retain-on-failure"
    },

    webServer: {
        command:
            "python -m uvicorn api.app:app " +
            "--host 127.0.0.1 --port 8000 --no-access-log",

        url: "http://127.0.0.1:8000/ready",

        timeout: 120000,

        reuseExistingServer: false
    }
});
