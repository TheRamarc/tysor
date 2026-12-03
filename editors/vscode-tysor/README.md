# Tysor Editor Support (VS Code / Antigravity / Cursor)

TextMate syntax highlighting and editor configuration for `.ty` files.

## Quick Local Install (Symlink)

Link this folder into your editor's extensions directory and reload the window:

- **VS Code:**
  ```sh
  ln -s "$(pwd)/editors/vscode-tysor" ~/.vscode/extensions/tysor
  ```
- **Antigravity:**
  ```sh
  ln -s "$(pwd)/editors/vscode-tysor" ~/.antigravity/extensions/tysor
  ```
- **Cursor:**
  ```sh
  ln -s "$(pwd)/editors/vscode-tysor" ~/.cursor/extensions/tysor
  ```

## Test Without Installing

Launch a new editor window with only this extension loaded:

```sh
code --extensionDevelopmentPath="$(pwd)/editors/vscode-tysor" examples/07_adamw_rms_norm_training.ty
```
