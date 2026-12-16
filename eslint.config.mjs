// Check the repository's JavaScript sources; TypeScript has separate tooling.
export default [
  {
    files: ["docs/astro-site/**/*.mjs","tests/workflows/**/*.cjs","eslint.config.mjs"],
    rules: {
      "no-const-assign": "error",
      "no-dupe-args": "error",
      "no-dupe-keys": "error",
      "no-import-assign": "error",
      "no-unexpected-multiline": "error",
      "no-unreachable": "error",
      "valid-typeof": "error",
    },
  },
];
