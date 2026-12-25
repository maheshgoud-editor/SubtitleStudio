; Subtitle Studio Inno Setup installer script.
; Automatically detects `tara-model.zip` and `apex-model.zip` (or extracted
; `tara` / `apex` folders) in the SAME folder as SubtitleStudio-Setup.exe and
; installs them into {app}\models\asr\ so the app runs 100% offline.

#define MyAppName "Subtitle Studio"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "Mahesh Goud"
#define MyAppExeName "SubtitleStudio.exe"

[Setup]
AppId={{8D6B4F9A-5E3C-4C1B-9A2E-1F7C8B9D0E21}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\SubtitleStudio
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
OutputDir=dist_installer
OutputBaseFilename=SubtitleStudio-Setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: checkedonce

[Files]
Source: "dist\SubtitleStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  SrcDir, DestAsr, TaraZip, ApexZip, TaraDir, ApexDir: String;
  ResultCode: Integer;
begin
  if CurStep = ssPostInstall then
  begin
    SrcDir := ExpandConstant('{src}');
    DestAsr := ExpandConstant('{app}\models\asr');
    ForceDirectories(DestAsr);

    TaraZip := AddBackslash(SrcDir) + 'tara-model.zip';
    ApexZip := AddBackslash(SrcDir) + 'apex-model.zip';
    TaraDir := AddBackslash(SrcDir) + 'tara';
    ApexDir := AddBackslash(SrcDir) + 'apex';

    if FileExists(TaraZip) then
    begin
      WizardForm.StatusLabel.Caption := 'Installing Tara Hindi/Hinglish model (1.5 GB), please wait...';
      Exec('powershell.exe',
        '-NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath ''' + TaraZip + ''' -DestinationPath ''' + DestAsr + '\tara'' -Force"',
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
    end
    else if DirExists(TaraDir) then
    begin
      WizardForm.StatusLabel.Caption := 'Copying Tara Hindi/Hinglish model...';
      Exec('xcopy.exe', '"' + TaraDir + '" "' + DestAsr + '\tara\" /E /I /Y /Q',
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
    end;

    if FileExists(ApexZip) then
    begin
      WizardForm.StatusLabel.Caption := 'Installing Hinglish-Apex model (800 MB), please wait...';
      Exec('powershell.exe',
        '-NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath ''' + ApexZip + ''' -DestinationPath ''' + DestAsr + '\apex'' -Force"',
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
    end
    else if DirExists(ApexDir) then
    begin
      WizardForm.StatusLabel.Caption := 'Copying Hinglish-Apex model...';
      Exec('xcopy.exe', '"' + ApexDir + '" "' + DestAsr + '\apex\" /E /I /Y /Q',
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
    end;
  end;
end;

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
