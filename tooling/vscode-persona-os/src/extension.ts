/**
 * Persona OS VS Code Extension
 *
 * Activates a Language Server Client that spawns the Python LSP server
 * (`persona_os.lsp`) and forwards diagnostics to VS Code's Problems panel.
 *
 * Activation: any file that matches the `persona-yaml` language id
 * (*.persona.yaml, *.persona.yml, or files starting with `# persona-os`).
 *
 * The Python LSP server is launched as a child process in stdio mode using
 * the configured Python interpreter (defaults to `python` on PATH, or the
 * workspace Python selected via the Python extension).
 */

import * as path from 'path';
import * as vscode from 'vscode';
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
  TransportKind,
  Executable,
} from 'vscode-languageclient/node';

let client: LanguageClient | undefined;

// -------------------------------------------------------------------------
// Activation
// -------------------------------------------------------------------------

export function activate(context: vscode.ExtensionContext): void {
  const config = vscode.workspace.getConfiguration('personaOS.lsp');

  if (!config.get<boolean>('enabled', true)) {
    return;
  }

  // Register commands
  context.subscriptions.push(
    vscode.commands.registerCommand('personaOS.restartLSP', restartLSP),
    vscode.commands.registerCommand('personaOS.lintFile', lintCurrentFile),
  );

  startClient(context);
}

export function deactivate(): Thenable<void> | undefined {
  if (client) {
    return client.stop();
  }
}

// -------------------------------------------------------------------------
// LSP client lifecycle
// -------------------------------------------------------------------------

function startClient(context: vscode.ExtensionContext): void {
  const pythonPath = resolvePython();
  const serverOptions: ServerOptions = buildServerOptions(pythonPath);

  const clientOptions: LanguageClientOptions = {
    // Activate for persona-yaml language id AND plain YAML files so users
    // don't need to rename files — the server ignores non-persona YAML.
    documentSelector: [
      { scheme: 'file', language: 'persona-yaml' },
      { scheme: 'file', language: 'yaml', pattern: '**/*.yaml' },
      { scheme: 'file', language: 'yaml', pattern: '**/*.yml' },
    ],
    synchronize: {
      // Re-lint when the file is saved
      fileEvents: vscode.workspace.createFileSystemWatcher('**/*.{yaml,yml}'),
    },
    outputChannelName: 'Persona OS LSP',
  };

  client = new LanguageClient(
    'persona-os-lsp',
    'Persona OS Language Server',
    serverOptions,
    clientOptions,
  );

  client.start();
  context.subscriptions.push({ dispose: () => client?.stop() });
}

async function restartLSP(): Promise<void> {
  if (client) {
    await client.stop();
    client = undefined;
  }
  // Re-read the extension context is not available here, but we can
  // register a one-shot reload via the extension host.
  vscode.commands.executeCommand('workbench.action.reloadWindow');
}

async function lintCurrentFile(): Promise<void> {
  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    vscode.window.showWarningMessage('No active editor.');
    return;
  }
  // Trigger lint by closing and re-opening the document via the LSP protocol
  await vscode.commands.executeCommand('editor.action.revealDefinition');
  // The server publishes diagnostics on didOpen/didChange — just show problems
  vscode.commands.executeCommand('workbench.panel.markers.view.focus');
}

// -------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------

function resolvePython(): string {
  const configured = vscode.workspace
    .getConfiguration('personaOS.lsp')
    .get<string>('pythonPath', '');
  if (configured && configured.trim()) {
    return configured.trim();
  }

  // Try to read from the Python extension
  const pythonExt = vscode.extensions.getExtension('ms-python.python');
  if (pythonExt) {
    const active = pythonExt.exports?.settings?.getExecutionDetails?.()?.execCommand;
    if (active && active.length > 0) {
      return active[0];
    }
  }

  return 'python';
}

function buildServerOptions(pythonPath: string): ServerOptions {
  const serverCommand: Executable = {
    command: pythonPath,
    args: ['-m', 'persona_os.lsp'],
    transport: TransportKind.stdio,
    options: {
      // Inherit PATH so the Python env has access to installed packages
      env: { ...process.env },
    },
  };

  return {
    run:   serverCommand,
    debug: serverCommand,
  };
}
