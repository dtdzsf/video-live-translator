Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = rootDir

pythonwPath = fso.BuildPath(rootDir, ".venv\Scripts\pythonw.exe")
depsFlag = fso.BuildPath(rootDir, ".venv\.deps_installed")
batPath = fso.BuildPath(rootDir, "start_windows.bat")

args = ""
For Each arg In WScript.Arguments
    args = args & " """ & arg & """"
Next

If fso.FileExists(pythonwPath) And fso.FileExists(depsFlag) Then
    shell.Run """" & pythonwPath & """ -m video_translator" & args, 0, False
Else
    shell.Run """" & batPath & """" & args, 1, False
End If
