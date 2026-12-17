; Installeur de mise à jour Inno Setup — DeRushLab (maj_011)
#define MyAppName "DeRushLab"
#define MyUpdateId "maj_011"
#define MyAppVersion "0.2.4"
#define MyAppExeName "DeRushLab.exe"

[Setup]
AppId={{8D6F7A21-4E9B-4A3C-9F12-7E5A1B2C3D4E}
AppName={#MyAppName} (Mise à jour {#MyUpdateId})
AppVersion={#MyAppVersion}
AppPublisher=DeRushLab
DefaultDirName={localappdata}\Programs\DeRushLab
UsePreviousAppDir=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
SetupIconFile=assets\derushlab.ico
OutputDir=update\{#MyUpdateId}
OutputBaseFilename=DeRushLab_Update_{#MyUpdateId}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[InstallDelete]
Type: filesandordirs; Name: "{app}\nvidia_cuda"

[Files]
Source: "dist\DeRushLab\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
