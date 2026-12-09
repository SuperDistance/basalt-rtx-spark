#Requires -RunAsAdministrator
<#
Grants "Lock pages in memory" (SeLockMemoryPrivilege) to one Windows account, so Basalt can hold
the n-gram table (--ple-io ram) and its pinned buffers on 2 MiB large pages instead of 4 KB pages.
Windows 11 Home has no secpol.msc, so this calls the same LSA function secpol uses.

Run from an elevated PowerShell:
    powershell -ExecutionPolicy Bypass -File .\grant-lock-pages.ps1
    powershell -ExecutionPolicy Bypass -File .\grant-lock-pages.ps1 -User MYPC\me
The right takes effect at the account's next sign-in (sign out and back in, or restart).
Undo: run again with -Remove.

What it allows: programs running as this account may keep memory they allocate locked in RAM
(never paged out). It does not grant administrator rights or access to other users' data.
#>
param(
    [string]$User = "$env:USERDOMAIN\$env:USERNAME",
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class LsaRights {
    [StructLayout(LayoutKind.Sequential)]
    struct LSA_UNICODE_STRING { public ushort Length; public ushort MaximumLength; public IntPtr Buffer; }
    [StructLayout(LayoutKind.Sequential)]
    struct LSA_OBJECT_ATTRIBUTES { public int Length; public IntPtr RootDirectory; public IntPtr ObjectName;
        public uint Attributes; public IntPtr SecurityDescriptor; public IntPtr SecurityQualityOfService; }
    [DllImport("advapi32.dll")] static extern uint LsaOpenPolicy(IntPtr system, ref LSA_OBJECT_ATTRIBUTES attr, uint access, out IntPtr handle);
    [DllImport("advapi32.dll")] static extern uint LsaAddAccountRights(IntPtr handle, byte[] sid, LSA_UNICODE_STRING[] rights, uint count);
    [DllImport("advapi32.dll")] static extern uint LsaRemoveAccountRights(IntPtr handle, byte[] sid, bool all, LSA_UNICODE_STRING[] rights, uint count);
    [DllImport("advapi32.dll")] static extern uint LsaClose(IntPtr handle);
    [DllImport("advapi32.dll")] static extern int LsaNtStatusToWinError(uint status);
    public static int Change(byte[] sid, string right, bool add) {
        var attr = new LSA_OBJECT_ATTRIBUTES();
        attr.Length = Marshal.SizeOf(attr);
        IntPtr h;
        uint st = LsaOpenPolicy(IntPtr.Zero, ref attr, 0x00000010 | 0x00000800, out h);   // POLICY_CREATE_ACCOUNT | POLICY_LOOKUP_NAMES
        if (st != 0) return LsaNtStatusToWinError(st);
        var s = new LSA_UNICODE_STRING();
        s.Buffer = Marshal.StringToHGlobalUni(right);
        s.Length = (ushort) (right.Length * 2);
        s.MaximumLength = (ushort) (right.Length * 2 + 2);
        try {
            st = add ? LsaAddAccountRights(h, sid, new[] { s }, 1) : LsaRemoveAccountRights(h, sid, false, new[] { s }, 1);
        } finally {
            Marshal.FreeHGlobal(s.Buffer);
            LsaClose(h);
        }
        return st == 0 ? 0 : LsaNtStatusToWinError(st);
    }
}
'@

$sid = (New-Object System.Security.Principal.NTAccount($User)).Translate([System.Security.Principal.SecurityIdentifier])
$bytes = New-Object byte[] ($sid.BinaryLength)
$sid.GetBinaryForm($bytes, 0)
$err = [LsaRights]::Change($bytes, 'SeLockMemoryPrivilege', -not $Remove)
if ($err -ne 0) { throw "LSA call failed for $User (Windows error $err)" }
$verb = if ($Remove) { 'Removed' } else { 'Granted' }
Write-Host "$verb 'Lock pages in memory' for $User ($($sid.Value)). Sign out and back in for it to take effect."
