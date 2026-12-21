# mute_game.ps1 - mute (or unmute) ONLY Trackmania's sound, like its slider in the Windows
# Volume Mixer. Uses Windows' own audio API; nothing else on the PC is touched.
#   powershell -ExecutionPolicy Bypass -File trackbot\tools\mute_game.ps1          (mute)
#   powershell -ExecutionPolicy Bypass -File trackbot\tools\mute_game.ps1 -Unmute  (sound back)
param([switch]$Unmute, [string]$ProcessName = "TmForever")

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace TrackBotAudio {
  [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator {}
  [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IMMDeviceEnumerator { int NotImpl1(); [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice dev); }
  [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IMMDevice { [PreserveSig] int Activate(ref Guid iid, int ctx, IntPtr p, [MarshalAs(UnmanagedType.IUnknown)] out object o); }
  [Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IAudioSessionManager2 { int NotImpl1(); int NotImpl2(); [PreserveSig] int GetSessionEnumerator(out IAudioSessionEnumerator e); }
  [Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IAudioSessionEnumerator { [PreserveSig] int GetCount(out int n); [PreserveSig] int GetSession(int i, out IAudioSessionControl2 s); }
  [Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IAudioSessionControl2 { int N0(); int N1(); int N2(); int N3(); int N4(); int N5(); int N6(); int N7(); int N8(); int N9(); int N10(); [PreserveSig] int GetProcessId(out uint pid); }
  [Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface ISimpleAudioVolume { int SetMasterVolume(float v, ref Guid c); int GetMasterVolume(out float v); [PreserveSig] int SetMute(bool m, ref Guid c); [PreserveSig] int GetMute(out bool m); }
  public static class Mixer {
    public static int SetMute(int[] pids, bool mute) {
      var en = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
      IMMDevice dev; en.GetDefaultAudioEndpoint(0, 1, out dev);          // speakers, multimedia
      Guid iid = typeof(IAudioSessionManager2).GUID; object o;
      dev.Activate(ref iid, 23, IntPtr.Zero, out o);
      IAudioSessionEnumerator se; ((IAudioSessionManager2)o).GetSessionEnumerator(out se);
      int n, done = 0; se.GetCount(out n);
      for (int i = 0; i < n; i++) {
        IAudioSessionControl2 s; se.GetSession(i, out s);
        uint pid; s.GetProcessId(out pid);
        if (Array.IndexOf(pids, (int)pid) < 0) continue;
        Guid g = Guid.Empty; ((ISimpleAudioVolume)s).SetMute(mute, ref g); done++;
      }
      return done;
    }
  }
}
"@

$pids = @(Get-Process $ProcessName -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
if (-not $pids) { "$ProcessName is not running."; exit 0 }
$n = [TrackBotAudio.Mixer]::SetMute([int[]]$pids, -not $Unmute)
if ($n -eq 0) { "$ProcessName has no sound session yet (it opens one when it first plays sound). Run this again in a moment." }
elseif ($Unmute) { "$ProcessName sound is back on." }
else { "$ProcessName is muted ($n sound session)." }
