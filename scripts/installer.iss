; Inno Setup 6 Script for AU Studio (Among Us AI Clipper)
; Compiled automatically by GitHub Actions (.github/workflows/release.yml) or locally via `iscc scripts\installer.iss`
; Installs into user-writable %LocalAppData%\AU-Studio (no admin UAC wall, full in-app auto-update support!)

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

#ifndef StageDir
  #define StageDir "..\dist\stage"
#endif

#define AppName "AU Studio - Among Us AI 剪辑师"
#define AppExeName "启动剪辑师.bat"

[Setup]
AppId={{8F6C3E12-4A7B-4D9E-9B21-7C5E8A1D3F04}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=AU Studio Open Source
AppPublisherURL=https://github.com/magicscp7-crypto/AmongUs-AI-Clipper
AppSupportURL=https://github.com/magicscp7-crypto/AmongUs-AI-Clipper/issues
DefaultDirName={localappdata}\AU-Studio
DefaultGroupName=AU Studio
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=AU-Studio-Setup-v{#AppVersion}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式 (Create Desktop Shortcut)"; GroupDescription: "快捷方式:"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\启动 AU Studio"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{group}\配置环境（硬件体检与语音升级）"; Filename: "{app}\配置环境.bat"; WorkingDir: "{app}"
Name: "{group}\使用说明书"; Filename: "{app}\使用说明书.md"
Name: "{group}\卸载 AU Studio"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AU Studio 剪辑师"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\配置环境.bat"; WorkingDir: "{app}"; Description: "立即运行硬件体检与依赖安装向导（推荐）"; Flags: nowait postinstall skipifsilent shellexec
