Unicode True
!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!define REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Nexus"
Name "Nexus ${VERSION}"
OutFile "NexusWizard.exe"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\Nexus"
InstallDirRegKey HKCU "${REGKEY}" "InstallLocation"
SetCompressor /SOLID lzma
SetCompressorDictSize 8
ManifestDPIAware True
!define MUI_ICON "nexus.ico"
!define MUI_UNICON "nexus.ico"
!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "payload\LICENSE.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\nexus.exe"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "Turkish"
LangString LinkName ${LANG_ENGLISH} "Desktop shortcut"
LangString LinkName ${LANG_TURKISH} "Masaüstü kısayolu"
LangString WrongDir ${LANG_ENGLISH} "Select an empty directory or the existing Nexus installation."
LangString WrongDir ${LANG_TURKISH} "Boş bir klasör veya mevcut Nexus kurulum klasörünü seçin."
LangString BusyApp ${LANG_ENGLISH} "Close Nexus and its local server or MCP clients, then click Retry. No files have been changed."
LangString BusyApp ${LANG_TURKISH} "Nexus uygulamasını, yerel sunucuyu ve Nexus kullanan MCP istemcilerini kapatıp Yeniden Dene seçeneğini seçin. Henüz hiçbir dosya değiştirilmedi."
Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "Nexus requires Windows x64." /SD IDOK
    Abort
  ${EndIf}
FunctionEnd
Section "Nexus • CUDA + OpenVINO" Core
  SectionIn RO
  IfFileExists "$INSTDIR\nexus-installed.txt" ready
  IfFileExists "$INSTDIR\*.*" 0 ready
  MessageBox MB_ICONSTOP "$(WrongDir)" /SD IDOK
  Abort
ready:
  IfFileExists "$INSTDIR\nexus.exe" 0 install
  System::Call 'kernel32::CreateFileW(w "$INSTDIR\nexus.exe", i 0x40000000, i 0, p 0, i 3, i 0, p 0) p.r0'
  ${If} $0 == -1
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(BusyApp)" /SD IDCANCEL IDRETRY ready
    Abort
  ${EndIf}
  System::Call 'kernel32::CloseHandle(p r0)'
install:
  SetOutPath "$INSTDIR"
  File /r "payload\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\Nexus.lnk" "$INSTDIR\nexus.exe"
  WriteRegStr HKCU "${REGKEY}" "DisplayName" "Nexus"
  WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${REGKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\nexus.exe"
  WriteRegStr HKCU "${REGKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${REGKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${REGKEY}" "NoRepair" 1
SectionEnd
Section /o "$(LinkName)" Desktop
  CreateShortcut "$DESKTOP\Nexus.lnk" "$INSTDIR\nexus.exe"
  WriteRegDWORD HKCU "${REGKEY}" "DesktopLink" 1
SectionEnd
Section "Uninstall"
  ReadRegDWORD $0 HKCU "${REGKEY}" "DesktopLink"
  ${If} $0 == 1
    Delete "$DESKTOP\Nexus.lnk"
  ${EndIf}
  Delete "$SMPROGRAMS\Nexus.lnk"
  !include "remove.nsh"
  Delete "$INSTDIR\Uninstall.exe"
  DeleteRegKey HKCU "${REGKEY}"
  RMDir "$INSTDIR"
SectionEnd
