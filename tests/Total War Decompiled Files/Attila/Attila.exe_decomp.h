typedef unsigned char   undefined;

typedef unsigned char    bool;
typedef unsigned char    byte;
typedef unsigned int    dword;
float10
typedef unsigned long long    GUID;
typedef pointer32 ImageBaseOffset32;

typedef long long    longlong;
typedef unsigned char    uchar;
typedef unsigned int    uint;
typedef unsigned long    ulong;
typedef unsigned long long    ulonglong;
typedef unsigned char    undefined1;
typedef unsigned short    undefined2;
typedef unsigned int    undefined4;
typedef unsigned long long    undefined8;
typedef unsigned short    ushort;
typedef unsigned short    wchar16;
typedef short    wchar_t;
typedef unsigned short    word;
#define unkbyte9   unsigned long long
#define unkbyte10   unsigned long long
#define unkbyte11   unsigned long long
#define unkbyte12   unsigned long long
#define unkbyte13   unsigned long long
#define unkbyte14   unsigned long long
#define unkbyte15   unsigned long long
#define unkbyte16   unsigned long long

#define unkuint9   unsigned long long
#define unkuint10   unsigned long long
#define unkuint11   unsigned long long
#define unkuint12   unsigned long long
#define unkuint13   unsigned long long
#define unkuint14   unsigned long long
#define unkuint15   unsigned long long
#define unkuint16   unsigned long long

#define unkint9   long long
#define unkint10   long long
#define unkint11   long long
#define unkint12   long long
#define unkint13   long long
#define unkint14   long long
#define unkint15   long long
#define unkint16   long long

#define unkfloat1   float
#define unkfloat2   float
#define unkfloat3   float
#define unkfloat5   double
#define unkfloat6   double
#define unkfloat7   double
#define unkfloat9   long double
#define unkfloat11   long double
#define unkfloat12   long double
#define unkfloat13   long double
#define unkfloat14   long double
#define unkfloat15   long double
#define unkfloat16   long double

#define BADSPACEBASE   void
#define code   void

typedef struct _s_HandlerType _s_HandlerType, *P_s_HandlerType;

typedef struct TypeDescriptor TypeDescriptor, *PTypeDescriptor;

typedef int ptrdiff_t;

struct TypeDescriptor {
    void *pVFTable;
    void *spare;
    char name[0];
};

struct _s_HandlerType {
    uint adjectives;
    struct TypeDescriptor *pType;
    ptrdiff_t dispCatchObj;
    void *addressOfHandler;
};

typedef union IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryUnion IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryUnion, *PIMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryUnion;

typedef struct IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct, *PIMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct;

struct IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct {
    dword OffsetToDirectory:31;
    dword DataIsDirectory:1;
};

union IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryUnion {
    dword OffsetToData;
    struct IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryStruct;
};

typedef struct _s_FuncInfo _s_FuncInfo, *P_s_FuncInfo;

typedef int __ehstate_t;

typedef struct _s_UnwindMapEntry _s_UnwindMapEntry, *P_s_UnwindMapEntry;

typedef struct _s_UnwindMapEntry UnwindMapEntry;

typedef struct _s_TryBlockMapEntry _s_TryBlockMapEntry, *P_s_TryBlockMapEntry;

typedef struct _s_TryBlockMapEntry TryBlockMapEntry;

typedef struct _s_ESTypeList _s_ESTypeList, *P_s_ESTypeList;

typedef struct _s_ESTypeList ESTypeList;

typedef struct _s_HandlerType HandlerType;

struct _s_FuncInfo {
    uint magicNumber_and_bbtFlags;
    __ehstate_t maxState;
    UnwindMapEntry *pUnwindMap;
    uint nTryBlocks;
    TryBlockMapEntry *pTryBlockMap;
    uint nIPMapEntries;
    void *pIPToStateMap;
    ESTypeList *pESTypeList;
    int EHFlags;
};

struct _s_UnwindMapEntry {
    __ehstate_t toState;
    void (*action)(void);
};

struct _s_ESTypeList {
    int nCount;
    HandlerType *pTypeArray;
};

struct _s_TryBlockMapEntry {
    __ehstate_t tryLow;
    __ehstate_t tryHigh;
    __ehstate_t catchHigh;
    int nCatches;
    HandlerType *pHandlerArray;
};

typedef struct _s__RTTIBaseClassDescriptor _s__RTTIBaseClassDescriptor, *P_s__RTTIBaseClassDescriptor;

typedef struct PMD PMD, *PPMD;

typedef struct _s__RTTIClassHierarchyDescriptor _s__RTTIClassHierarchyDescriptor, *P_s__RTTIClassHierarchyDescriptor;

typedef struct _s__RTTIClassHierarchyDescriptor RTTIClassHierarchyDescriptor;

typedef struct _s__RTTIBaseClassDescriptor RTTIBaseClassDescriptor;

struct PMD {
    ptrdiff_t mdisp;
    ptrdiff_t pdisp;
    ptrdiff_t vdisp;
};

struct _s__RTTIBaseClassDescriptor {
    struct TypeDescriptor *pTypeDescriptor; // ref to TypeDescriptor (RTTI 0) for class
    dword numContainedBases; // count of extended classes in BaseClassArray (RTTI 2)
    struct PMD where; // member displacement structure
    dword attributes; // bit flags
    RTTIClassHierarchyDescriptor *pClassHierarchyDescriptor; // ref to ClassHierarchyDescriptor (RTTI 3) for class
};

struct _s__RTTIClassHierarchyDescriptor {
    dword signature;
    dword attributes; // bit flags
    dword numBaseClasses; // number of base classes (i.e. rtti1Count)
    RTTIBaseClassDescriptor **pBaseClassArray; // ref to BaseClassArray (RTTI 2)
};

typedef struct type_info type_info, *Ptype_info;

struct type_info { // PlaceHolder Class Structure
};

typedef struct CLIENT_ID CLIENT_ID, *PCLIENT_ID;

struct CLIENT_ID {
    void *UniqueProcess;
    void *UniqueThread;
};

typedef ulonglong __uint64;

typedef struct _s__RTTICompleteObjectLocator _s__RTTICompleteObjectLocator, *P_s__RTTICompleteObjectLocator;

typedef struct _s__RTTICompleteObjectLocator RTTICompleteObjectLocator;

struct _s__RTTICompleteObjectLocator {
    dword signature;
    dword offset; // offset of vbtable within class
    dword cdOffset; // constructor displacement offset
    struct TypeDescriptor *pTypeDescriptor; // ref to TypeDescriptor (RTTI 0) for class
    RTTIClassHierarchyDescriptor *pClassDescriptor; // ref to ClassHierarchyDescriptor (RTTI 3)
};

typedef struct _s_FuncInfo FuncInfo;

typedef struct _cpinfo _cpinfo, *P_cpinfo;

typedef uint UINT;

typedef uchar BYTE;

struct _cpinfo {
    UINT MaxCharSize;
    BYTE DefaultChar[2];
    BYTE LeadByte[12];
};

typedef struct _cpinfo *LPCPINFO;

typedef struct _SYSTEM_INFO _SYSTEM_INFO, *P_SYSTEM_INFO;

typedef union _union_530 _union_530, *P_union_530;

typedef ulong DWORD;

typedef void *LPVOID;

typedef ulong ULONG_PTR;

typedef ULONG_PTR DWORD_PTR;

typedef ushort WORD;

typedef struct _struct_531 _struct_531, *P_struct_531;

struct _struct_531 {
    WORD wProcessorArchitecture;
    WORD wReserved;
};

union _union_530 {
    DWORD dwOemId;
    struct _struct_531 s;
};

struct _SYSTEM_INFO {
    union _union_530 u;
    DWORD dwPageSize;
    LPVOID lpMinimumApplicationAddress;
    LPVOID lpMaximumApplicationAddress;
    DWORD_PTR dwActiveProcessorMask;
    DWORD dwNumberOfProcessors;
    DWORD dwProcessorType;
    DWORD dwAllocationGranularity;
    WORD wProcessorLevel;
    WORD wProcessorRevision;
};

typedef struct _OVERLAPPED _OVERLAPPED, *P_OVERLAPPED;

typedef union _union_518 _union_518, *P_union_518;

typedef void *HANDLE;

typedef struct _struct_519 _struct_519, *P_struct_519;

typedef void *PVOID;

struct _struct_519 {
    DWORD Offset;
    DWORD OffsetHigh;
};

union _union_518 {
    struct _struct_519 s;
    PVOID Pointer;
};

struct _OVERLAPPED {
    ULONG_PTR Internal;
    ULONG_PTR InternalHigh;
    union _union_518 u;
    HANDLE hEvent;
};

typedef struct _WIN32_FIND_DATAW _WIN32_FIND_DATAW, *P_WIN32_FIND_DATAW;

typedef struct _WIN32_FIND_DATAW *LPWIN32_FIND_DATAW;

typedef struct _FILETIME _FILETIME, *P_FILETIME;

typedef struct _FILETIME FILETIME;

typedef wchar_t WCHAR;

struct _FILETIME {
    DWORD dwLowDateTime;
    DWORD dwHighDateTime;
};

struct _WIN32_FIND_DATAW {
    DWORD dwFileAttributes;
    FILETIME ftCreationTime;
    FILETIME ftLastAccessTime;
    FILETIME ftLastWriteTime;
    DWORD nFileSizeHigh;
    DWORD nFileSizeLow;
    DWORD dwReserved0;
    DWORD dwReserved1;
    WCHAR cFileName[260];
    WCHAR cAlternateFileName[14];
};

typedef struct _SECURITY_ATTRIBUTES _SECURITY_ATTRIBUTES, *P_SECURITY_ATTRIBUTES;

typedef struct _SECURITY_ATTRIBUTES *LPSECURITY_ATTRIBUTES;

typedef int BOOL;

struct _SECURITY_ATTRIBUTES {
    DWORD nLength;
    LPVOID lpSecurityDescriptor;
    BOOL bInheritHandle;
};

typedef enum _FINDEX_INFO_LEVELS {
    FindExInfoStandard=0,
    FindExInfoBasic=1,
    FindExInfoMaxInfoLevel=2
} _FINDEX_INFO_LEVELS;

typedef enum _FINDEX_INFO_LEVELS FINDEX_INFO_LEVELS;

typedef struct _PROCESS_INFORMATION _PROCESS_INFORMATION, *P_PROCESS_INFORMATION;

typedef struct _PROCESS_INFORMATION *LPPROCESS_INFORMATION;

struct _PROCESS_INFORMATION {
    HANDLE hProcess;
    HANDLE hThread;
    DWORD dwProcessId;
    DWORD dwThreadId;
};

typedef enum _FINDEX_SEARCH_OPS {
    FindExSearchNameMatch=0,
    FindExSearchLimitToDirectories=1,
    FindExSearchLimitToDevices=2,
    FindExSearchMaxSearchOp=3
} _FINDEX_SEARCH_OPS;

typedef long LONG;

typedef struct _EXCEPTION_POINTERS _EXCEPTION_POINTERS, *P_EXCEPTION_POINTERS;

typedef LONG (*PTOP_LEVEL_EXCEPTION_FILTER)(struct _EXCEPTION_POINTERS *);

typedef PTOP_LEVEL_EXCEPTION_FILTER LPTOP_LEVEL_EXCEPTION_FILTER;

typedef struct _EXCEPTION_RECORD _EXCEPTION_RECORD, *P_EXCEPTION_RECORD;

typedef struct _EXCEPTION_RECORD EXCEPTION_RECORD;

typedef EXCEPTION_RECORD *PEXCEPTION_RECORD;

typedef struct _CONTEXT _CONTEXT, *P_CONTEXT;

typedef struct _CONTEXT CONTEXT;

typedef CONTEXT *PCONTEXT;

typedef struct _FLOATING_SAVE_AREA _FLOATING_SAVE_AREA, *P_FLOATING_SAVE_AREA;

typedef struct _FLOATING_SAVE_AREA FLOATING_SAVE_AREA;

struct _FLOATING_SAVE_AREA {
    DWORD ControlWord;
    DWORD StatusWord;
    DWORD TagWord;
    DWORD ErrorOffset;
    DWORD ErrorSelector;
    DWORD DataOffset;
    DWORD DataSelector;
    BYTE RegisterArea[80];
    DWORD Cr0NpxState;
};

struct _CONTEXT {
    DWORD ContextFlags;
    DWORD Dr0;
    DWORD Dr1;
    DWORD Dr2;
    DWORD Dr3;
    DWORD Dr6;
    DWORD Dr7;
    FLOATING_SAVE_AREA FloatSave;
    DWORD SegGs;
    DWORD SegFs;
    DWORD SegEs;
    DWORD SegDs;
    DWORD Edi;
    DWORD Esi;
    DWORD Ebx;
    DWORD Edx;
    DWORD Ecx;
    DWORD Eax;
    DWORD Ebp;
    DWORD Eip;
    DWORD SegCs;
    DWORD EFlags;
    DWORD Esp;
    DWORD SegSs;
    BYTE ExtendedRegisters[512];
};

struct _EXCEPTION_RECORD {
    DWORD ExceptionCode;
    DWORD ExceptionFlags;
    struct _EXCEPTION_RECORD *ExceptionRecord;
    PVOID ExceptionAddress;
    DWORD NumberParameters;
    ULONG_PTR ExceptionInformation[15];
};

struct _EXCEPTION_POINTERS {
    PEXCEPTION_RECORD ExceptionRecord;
    PCONTEXT ContextRecord;
};

typedef struct _SYSTEM_INFO *LPSYSTEM_INFO;

typedef struct _MEMORYSTATUSEX _MEMORYSTATUSEX, *P_MEMORYSTATUSEX;

typedef double ULONGLONG;

typedef ULONGLONG DWORDLONG;

struct _MEMORYSTATUSEX {
    DWORD dwLength;
    DWORD dwMemoryLoad;
    DWORDLONG ullTotalPhys;
    DWORDLONG ullAvailPhys;
    DWORDLONG ullTotalPageFile;
    DWORDLONG ullAvailPageFile;
    DWORDLONG ullTotalVirtual;
    DWORDLONG ullAvailVirtual;
    DWORDLONG ullAvailExtendedVirtual;
};

typedef struct _STARTUPINFOW _STARTUPINFOW, *P_STARTUPINFOW;

typedef WCHAR *LPWSTR;

typedef BYTE *LPBYTE;

struct _STARTUPINFOW {
    DWORD cb;
    LPWSTR lpReserved;
    LPWSTR lpDesktop;
    LPWSTR lpTitle;
    DWORD dwX;
    DWORD dwY;
    DWORD dwXSize;
    DWORD dwYSize;
    DWORD dwXCountChars;
    DWORD dwYCountChars;
    DWORD dwFillAttribute;
    DWORD dwFlags;
    WORD wShowWindow;
    WORD cbReserved2;
    LPBYTE lpReserved2;
    HANDLE hStdInput;
    HANDLE hStdOutput;
    HANDLE hStdError;
};

typedef struct _STARTUPINFOW *LPSTARTUPINFOW;

typedef struct _RTL_CRITICAL_SECTION _RTL_CRITICAL_SECTION, *P_RTL_CRITICAL_SECTION;

typedef struct _RTL_CRITICAL_SECTION RTL_CRITICAL_SECTION;

typedef RTL_CRITICAL_SECTION CRITICAL_SECTION;

typedef struct _RTL_CRITICAL_SECTION_DEBUG _RTL_CRITICAL_SECTION_DEBUG, *P_RTL_CRITICAL_SECTION_DEBUG;

typedef struct _RTL_CRITICAL_SECTION_DEBUG *PRTL_CRITICAL_SECTION_DEBUG;

typedef struct _LIST_ENTRY _LIST_ENTRY, *P_LIST_ENTRY;

typedef struct _LIST_ENTRY LIST_ENTRY;

struct _RTL_CRITICAL_SECTION {
    PRTL_CRITICAL_SECTION_DEBUG DebugInfo;
    LONG LockCount;
    LONG RecursionCount;
    HANDLE OwningThread;
    HANDLE LockSemaphore;
    ULONG_PTR SpinCount;
};

struct _LIST_ENTRY {
    struct _LIST_ENTRY *Flink;
    struct _LIST_ENTRY *Blink;
};

struct _RTL_CRITICAL_SECTION_DEBUG {
    WORD Type;
    WORD CreatorBackTraceIndex;
    struct _RTL_CRITICAL_SECTION *CriticalSection;
    LIST_ENTRY ProcessLocksList;
    DWORD EntryCount;
    DWORD ContentionCount;
    DWORD Flags;
    WORD CreatorBackTraceIndexHigh;
    WORD SpareWORD;
};

typedef struct _OVERLAPPED *LPOVERLAPPED;

typedef struct _MEMORYSTATUSEX *LPMEMORYSTATUSEX;

typedef enum _FINDEX_SEARCH_OPS FINDEX_SEARCH_OPS;

typedef struct _RTL_CRITICAL_SECTION *PRTL_CRITICAL_SECTION;

typedef PRTL_CRITICAL_SECTION LPCRITICAL_SECTION;

typedef struct DotNetPdbInfo DotNetPdbInfo, *PDotNetPdbInfo;

struct DotNetPdbInfo {
    char signature[4];
    GUID guid;
    dword age;
    char pdbpath[63];
};

typedef CRITICAL_SECTION _Rmtx;

typedef struct _iobuf _iobuf, *P_iobuf;

struct _iobuf {
    char *_ptr;
    int _cnt;
    char *_base;
    int _flag;
    int _file;
    int _charbuf;
    int _bufsiz;
    char *_tmpfname;
};

typedef struct _iobuf FILE;

typedef uint uintptr_t;

typedef uint size_t;

typedef ushort wint_t;

typedef int errno_t;

typedef size_t rsize_t;

typedef struct exception exception, *Pexception;

struct exception { // PlaceHolder Class Structure
};

typedef struct _IMAGE_SECTION_HEADER _IMAGE_SECTION_HEADER, *P_IMAGE_SECTION_HEADER;

typedef union _union_226 _union_226, *P_union_226;

union _union_226 {
    DWORD PhysicalAddress;
    DWORD VirtualSize;
};

struct _IMAGE_SECTION_HEADER {
    BYTE Name[8];
    union _union_226 Misc;
    DWORD VirtualAddress;
    DWORD SizeOfRawData;
    DWORD PointerToRawData;
    DWORD PointerToRelocations;
    DWORD PointerToLinenumbers;
    WORD NumberOfRelocations;
    WORD NumberOfLinenumbers;
    DWORD Characteristics;
};

typedef union _SLIST_HEADER _SLIST_HEADER, *P_SLIST_HEADER;

typedef struct _struct_299 _struct_299, *P_struct_299;

typedef struct _SINGLE_LIST_ENTRY _SINGLE_LIST_ENTRY, *P_SINGLE_LIST_ENTRY;

typedef struct _SINGLE_LIST_ENTRY SINGLE_LIST_ENTRY;

struct _SINGLE_LIST_ENTRY {
    struct _SINGLE_LIST_ENTRY *Next;
};

struct _struct_299 {
    SINGLE_LIST_ENTRY Next;
    WORD Depth;
    WORD Sequence;
};

union _SLIST_HEADER {
    ULONGLONG Alignment;
    struct _struct_299 s;
};

typedef enum _HEAP_INFORMATION_CLASS {
    HeapCompatibilityInformation=0,
    HeapEnableTerminationOnCorruption=1
} _HEAP_INFORMATION_CLASS;

typedef char CHAR;

typedef CHAR *LPCSTR;

typedef struct _MEMORY_BASIC_INFORMATION _MEMORY_BASIC_INFORMATION, *P_MEMORY_BASIC_INFORMATION;

typedef struct _MEMORY_BASIC_INFORMATION *PMEMORY_BASIC_INFORMATION;

typedef ULONG_PTR SIZE_T;

struct _MEMORY_BASIC_INFORMATION {
    PVOID BaseAddress;
    PVOID AllocationBase;
    DWORD AllocationProtect;
    SIZE_T RegionSize;
    DWORD State;
    DWORD Protect;
    DWORD Type;
};

typedef CHAR *LPSTR;

typedef DWORD ACCESS_MASK;

typedef union _LARGE_INTEGER _LARGE_INTEGER, *P_LARGE_INTEGER;

typedef struct _struct_19 _struct_19, *P_struct_19;

typedef struct _struct_20 _struct_20, *P_struct_20;

typedef double LONGLONG;

struct _struct_20 {
    DWORD LowPart;
    LONG HighPart;
};

struct _struct_19 {
    DWORD LowPart;
    LONG HighPart;
};

union _LARGE_INTEGER {
    struct _struct_19 s;
    struct _struct_20 u;
    LONGLONG QuadPart;
};

typedef union _LARGE_INTEGER LARGE_INTEGER;

typedef enum _HEAP_INFORMATION_CLASS HEAP_INFORMATION_CLASS;

typedef struct _IMAGE_SECTION_HEADER *PIMAGE_SECTION_HEADER;

typedef WCHAR *LPWCH;

typedef WCHAR *LPCWSTR;

typedef union _SLIST_HEADER *PSLIST_HEADER;

typedef LARGE_INTEGER *PLARGE_INTEGER;

typedef DWORD LCID;

typedef struct IMAGE_DOS_HEADER IMAGE_DOS_HEADER, *PIMAGE_DOS_HEADER;

struct IMAGE_DOS_HEADER {
    char e_magic[2]; // Magic number
    word e_cblp; // Bytes of last page
    word e_cp; // Pages in file
    word e_crlc; // Relocations
    word e_cparhdr; // Size of header in paragraphs
    word e_minalloc; // Minimum extra paragraphs needed
    word e_maxalloc; // Maximum extra paragraphs needed
    word e_ss; // Initial (relative) SS value
    word e_sp; // Initial SP value
    word e_csum; // Checksum
    word e_ip; // Initial IP value
    word e_cs; // Initial (relative) CS value
    word e_lfarlc; // File address of relocation table
    word e_ovno; // Overlay number
    word e_res[4][4]; // Reserved words
    word e_oemid; // OEM identifier (for e_oeminfo)
    word e_oeminfo; // OEM information; e_oemid specific
    word e_res2[10][10]; // Reserved words
    dword e_lfanew; // File address of new exe header
    byte e_program[64]; // Actual DOS program
};

typedef struct HKEY__ HKEY__, *PHKEY__;

struct HKEY__ {
    int unused;
};

typedef DWORD *LPDWORD;

typedef DWORD *PDWORD;

typedef struct HINSTANCE__ HINSTANCE__, *PHINSTANCE__;

typedef struct HINSTANCE__ *HINSTANCE;

struct HINSTANCE__ {
    int unused;
};

typedef HINSTANCE HMODULE;

typedef struct _FILETIME *LPFILETIME;

typedef int (*FARPROC)(void);

typedef WORD *LPWORD;

typedef struct HKEY__ *HKEY;

typedef HKEY *PHKEY;

typedef BOOL *LPBOOL;

typedef BYTE *PBYTE;

typedef void *LPCVOID;

typedef struct Var Var, *PVar;

struct Var {
    word wLength;
    word wValueLength;
    word wType;
};

typedef struct IMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct IMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct, *PIMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct;

struct IMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct {
    dword NameOffset:31;
    dword NameIsString:1;
};

typedef struct IMAGE_THUNK_DATA32 IMAGE_THUNK_DATA32, *PIMAGE_THUNK_DATA32;

struct IMAGE_THUNK_DATA32 {
    dword StartAddressOfRawData;
    dword EndAddressOfRawData;
    dword AddressOfIndex;
    dword AddressOfCallBacks;
    dword SizeOfZeroFill;
    dword Characteristics;
};

typedef struct IMAGE_LOAD_CONFIG_CODE_INTEGRITY IMAGE_LOAD_CONFIG_CODE_INTEGRITY, *PIMAGE_LOAD_CONFIG_CODE_INTEGRITY;

struct IMAGE_LOAD_CONFIG_CODE_INTEGRITY {
    word Flags;
    word Catalog;
    dword CatalogOffset;
    dword Reserved;
};

typedef struct IMAGE_DEBUG_DIRECTORY IMAGE_DEBUG_DIRECTORY, *PIMAGE_DEBUG_DIRECTORY;

struct IMAGE_DEBUG_DIRECTORY {
    dword Characteristics;
    dword TimeDateStamp;
    word MajorVersion;
    word MinorVersion;
    dword Type;
    dword SizeOfData;
    dword AddressOfRawData;
    dword PointerToRawData;
};

typedef struct StringTable StringTable, *PStringTable;

struct StringTable {
    word wLength;
    word wValueLength;
    word wType;
};

typedef struct IMAGE_SECTION_HEADER IMAGE_SECTION_HEADER, *PIMAGE_SECTION_HEADER;

typedef union Misc Misc, *PMisc;

typedef enum SectionFlags {
    IMAGE_SCN_TYPE_NO_PAD=8,
    IMAGE_SCN_RESERVED_0001=16,
    IMAGE_SCN_CNT_CODE=32,
    IMAGE_SCN_CNT_INITIALIZED_DATA=64,
    IMAGE_SCN_CNT_UNINITIALIZED_DATA=128,
    IMAGE_SCN_LNK_OTHER=256,
    IMAGE_SCN_LNK_INFO=512,
    IMAGE_SCN_RESERVED_0040=1024,
    IMAGE_SCN_LNK_REMOVE=2048,
    IMAGE_SCN_LNK_COMDAT=4096,
    IMAGE_SCN_GPREL=32768,
    IMAGE_SCN_MEM_16BIT=131072,
    IMAGE_SCN_MEM_PURGEABLE=131072,
    IMAGE_SCN_MEM_LOCKED=262144,
    IMAGE_SCN_MEM_PRELOAD=524288,
    IMAGE_SCN_ALIGN_1BYTES=1048576,
    IMAGE_SCN_ALIGN_2BYTES=2097152,
    IMAGE_SCN_ALIGN_4BYTES=3145728,
    IMAGE_SCN_ALIGN_8BYTES=4194304,
    IMAGE_SCN_ALIGN_16BYTES=5242880,
    IMAGE_SCN_ALIGN_32BYTES=6291456,
    IMAGE_SCN_ALIGN_64BYTES=7340032,
    IMAGE_SCN_ALIGN_128BYTES=8388608,
    IMAGE_SCN_ALIGN_256BYTES=9437184,
    IMAGE_SCN_ALIGN_512BYTES=10485760,
    IMAGE_SCN_ALIGN_1024BYTES=11534336,
    IMAGE_SCN_ALIGN_2048BYTES=12582912,
    IMAGE_SCN_ALIGN_4096BYTES=13631488,
    IMAGE_SCN_ALIGN_8192BYTES=14680064,
    IMAGE_SCN_LNK_NRELOC_OVFL=16777216,
    IMAGE_SCN_MEM_DISCARDABLE=33554432,
    IMAGE_SCN_MEM_NOT_CACHED=67108864,
    IMAGE_SCN_MEM_NOT_PAGED=134217728,
    IMAGE_SCN_MEM_SHARED=268435456,
    IMAGE_SCN_MEM_EXECUTE=536870912,
    IMAGE_SCN_MEM_READ=1073741824,
    IMAGE_SCN_MEM_WRITE=2147483648
} SectionFlags;

union Misc {
    dword PhysicalAddress;
    dword VirtualSize;
};

struct IMAGE_SECTION_HEADER {
    char Name[8];
    union Misc Misc;
    ImageBaseOffset32 VirtualAddress;
    dword SizeOfRawData;
    dword PointerToRawData;
    dword PointerToRelocations;
    dword PointerToLinenumbers;
    word NumberOfRelocations;
    word NumberOfLinenumbers;
    enum SectionFlags Characteristics;
};

typedef struct IMAGE_RESOURCE_DIR_STRING_U_8 IMAGE_RESOURCE_DIR_STRING_U_8, *PIMAGE_RESOURCE_DIR_STRING_U_8;

struct IMAGE_RESOURCE_DIR_STRING_U_8 {
    word Length;
    wchar16 NameString[4];
};

typedef struct IMAGE_DATA_DIRECTORY IMAGE_DATA_DIRECTORY, *PIMAGE_DATA_DIRECTORY;

struct IMAGE_DATA_DIRECTORY {
    ImageBaseOffset32 VirtualAddress;
    dword Size;
};

typedef struct IMAGE_RESOURCE_DATA_ENTRY IMAGE_RESOURCE_DATA_ENTRY, *PIMAGE_RESOURCE_DATA_ENTRY;

struct IMAGE_RESOURCE_DATA_ENTRY {
    dword OffsetToData;
    dword Size;
    dword CodePage;
    dword Reserved;
};

typedef struct IMAGE_RESOURCE_DIRECTORY IMAGE_RESOURCE_DIRECTORY, *PIMAGE_RESOURCE_DIRECTORY;

struct IMAGE_RESOURCE_DIRECTORY {
    dword Characteristics;
    dword TimeDateStamp;
    word MajorVersion;
    word MinorVersion;
    word NumberOfNamedEntries;
    word NumberOfIdEntries;
};

typedef union IMAGE_RESOURCE_DIRECTORY_ENTRY_NameUnion IMAGE_RESOURCE_DIRECTORY_ENTRY_NameUnion, *PIMAGE_RESOURCE_DIRECTORY_ENTRY_NameUnion;

union IMAGE_RESOURCE_DIRECTORY_ENTRY_NameUnion {
    struct IMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct IMAGE_RESOURCE_DIRECTORY_ENTRY_NameStruct;
    dword Name;
    word Id;
};

typedef struct IMAGE_OPTIONAL_HEADER32 IMAGE_OPTIONAL_HEADER32, *PIMAGE_OPTIONAL_HEADER32;

struct IMAGE_OPTIONAL_HEADER32 {
    word Magic;
    byte MajorLinkerVersion;
    byte MinorLinkerVersion;
    dword SizeOfCode;
    dword SizeOfInitializedData;
    dword SizeOfUninitializedData;
    ImageBaseOffset32 AddressOfEntryPoint;
    ImageBaseOffset32 BaseOfCode;
    ImageBaseOffset32 BaseOfData;
    pointer32 ImageBase;
    dword SectionAlignment;
    dword FileAlignment;
    word MajorOperatingSystemVersion;
    word MinorOperatingSystemVersion;
    word MajorImageVersion;
    word MinorImageVersion;
    word MajorSubsystemVersion;
    word MinorSubsystemVersion;
    dword Win32VersionValue;
    dword SizeOfImage;
    dword SizeOfHeaders;
    dword CheckSum;
    word Subsystem;
    word DllCharacteristics;
    dword SizeOfStackReserve;
    dword SizeOfStackCommit;
    dword SizeOfHeapReserve;
    dword SizeOfHeapCommit;
    dword LoaderFlags;
    dword NumberOfRvaAndSizes;
    struct IMAGE_DATA_DIRECTORY DataDirectory[16];
};

typedef struct IMAGE_RESOURCE_DIR_STRING_U_30 IMAGE_RESOURCE_DIR_STRING_U_30, *PIMAGE_RESOURCE_DIR_STRING_U_30;

struct IMAGE_RESOURCE_DIR_STRING_U_30 {
    word Length;
    wchar16 NameString[15];
};

typedef struct IMAGE_FILE_HEADER IMAGE_FILE_HEADER, *PIMAGE_FILE_HEADER;

struct IMAGE_FILE_HEADER {
    word Machine; // 332
    word NumberOfSections;
    dword TimeDateStamp;
    dword PointerToSymbolTable;
    dword NumberOfSymbols;
    word SizeOfOptionalHeader;
    word Characteristics;
};

typedef struct IMAGE_NT_HEADERS32 IMAGE_NT_HEADERS32, *PIMAGE_NT_HEADERS32;

struct IMAGE_NT_HEADERS32 {
    char Signature[4];
    struct IMAGE_FILE_HEADER FileHeader;
    struct IMAGE_OPTIONAL_HEADER32 OptionalHeader;
};

typedef struct StringFileInfo StringFileInfo, *PStringFileInfo;

struct StringFileInfo {
    word wLength;
    word wValueLength;
    word wType;
};

typedef struct IMAGE_RESOURCE_DIRECTORY_ENTRY IMAGE_RESOURCE_DIRECTORY_ENTRY, *PIMAGE_RESOURCE_DIRECTORY_ENTRY;

struct IMAGE_RESOURCE_DIRECTORY_ENTRY {
    union IMAGE_RESOURCE_DIRECTORY_ENTRY_NameUnion NameUnion;
    union IMAGE_RESOURCE_DIRECTORY_ENTRY_DirectoryUnion DirectoryUnion;
};

typedef struct IMAGE_RESOURCE_DIR_STRING_U_18 IMAGE_RESOURCE_DIR_STRING_U_18, *PIMAGE_RESOURCE_DIR_STRING_U_18;

struct IMAGE_RESOURCE_DIR_STRING_U_18 {
    word Length;
    wchar16 NameString[9];
};

typedef struct VS_VERSION_INFO VS_VERSION_INFO, *PVS_VERSION_INFO;

struct VS_VERSION_INFO {
    word StructLength;
    word ValueLength;
    word StructType;
    wchar16 Info[16];
    byte Padding[2];
    dword Signature;
    word StructVersion[2];
    word FileVersion[4];
    word ProductVersion[4];
    dword FileFlagsMask[2];
    dword FileFlags;
    dword FileOS;
    dword FileType;
    dword FileSubtype;
    dword FileTimestamp;
};

typedef struct IMAGE_BASE_RELOCATION IMAGE_BASE_RELOCATION, *PIMAGE_BASE_RELOCATION;

struct IMAGE_BASE_RELOCATION {
    dword VirtualAddress;
    dword SizeOfBlock;
};

typedef struct VarFileInfo VarFileInfo, *PVarFileInfo;

struct VarFileInfo {
    word wLength;
    word wValueLength;
    word wType;
};

typedef enum IMAGE_GUARD_FLAGS {
    IMAGE_GUARD_CF_INSTRUMENTED=256,
    IMAGE_GUARD_CFW_INSTRUMENTED=512,
    IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT=1024,
    IMAGE_GUARD_SECURITY_COOKIE_UNUSED=2048,
    IMAGE_GUARD_PROTECT_DELAYLOAD_IAT=4096,
    IMAGE_GUARD_DELAYLOAD_IAT_IN_ITS_OWN_SECTION=8192,
    IMAGE_GUARD_CF_EXPORT_SUPPRESSION_INFO_PRESENT=16384,
    IMAGE_GUARD_CF_ENABLE_EXPORT_SUPPRESSION=32768,
    IMAGE_GUARD_CF_LONGJUMP_TABLE_PRESENT=65536,
    IMAGE_GUARD_RF_INSTRUMENTED=131072,
    IMAGE_GUARD_RF_ENABLE=262144,
    IMAGE_GUARD_RF_STRICT=524288,
    IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK_1=268435456,
    IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK_2=536870912,
    IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK_4=1073741824,
    IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK_8=2147483648
} IMAGE_GUARD_FLAGS;

typedef struct StringInfo StringInfo, *PStringInfo;

struct StringInfo {
    word wLength;
    word wValueLength;
    word wType;
};

typedef struct IMAGE_LOAD_CONFIG_DIRECTORY32 IMAGE_LOAD_CONFIG_DIRECTORY32, *PIMAGE_LOAD_CONFIG_DIRECTORY32;

struct IMAGE_LOAD_CONFIG_DIRECTORY32 {
    dword Size;
    dword TimeDateStamp;
    word MajorVersion;
    word MinorVersion;
    dword GlobalFlagsClear;
    dword GlobalFlagsSet;
    dword CriticalSectionDefaultTimeout;
    dword DeCommitFreeBlockThreshold;
    dword DeCommitTotalFreeThreshold;
    pointer32 LockPrefixTable;
    dword MaximumAllocationSize;
    dword VirtualMemoryThreshold;
    dword ProcessHeapFlags;
    dword ProcessAffinityMask;
    word CsdVersion;
    word DependentLoadFlags;
    pointer32 EditList;
    pointer32 SecurityCookie;
    pointer32 SEHandlerTable;
    dword SEHandlerCount;
    pointer32 GuardCFCCheckFunctionPointer;
    pointer32 GuardCFDispatchFunctionPointer;
    pointer32 GuardCFFunctionTable;
    dword GuardCFFunctionCount;
    enum IMAGE_GUARD_FLAGS GuardFlags;
    struct IMAGE_LOAD_CONFIG_CODE_INTEGRITY CodeIntegrity;
    pointer32 GuardAddressTakenIatEntryTable;
    dword GuardAddressTakenIatEntryCount;
    pointer32 GuardLongJumpTargetTable;
    dword GuardLongJumpTargetCount;
    pointer32 DynamicValueRelocTable;
    pointer32 CHPEMetadataPointer;
    pointer32 GuardRFFailureRoutine;
    pointer32 GuardRFFailureRoutineFunctionPointer;
    dword DynamicValueRelocTableOffset;
    word DynamicValueRelocTableSection;
    word Reserved1;
    pointer32 GuardRFVerifyStackPointerFunctionPointer;
    dword HotPatchTableOffset;
    dword Reserved2;
    dword Reserved3;
};

typedef ACCESS_MASK REGSAM;

typedef LONG LSTATUS;

typedef struct <lambda_2b24c74d71094a6cd0cb82e44167d71b> <lambda_2b24c74d71094a6cd0cb82e44167d71b>, *P<lambda_2b24c74d71094a6cd0cb82e44167d71b>;

struct <lambda_2b24c74d71094a6cd0cb82e44167d71b> { // PlaceHolder Structure
};

typedef struct <lambda_3e16ef9562a7dcce91392c22ab16ea36> <lambda_3e16ef9562a7dcce91392c22ab16ea36>, *P<lambda_3e16ef9562a7dcce91392c22ab16ea36>;

struct <lambda_3e16ef9562a7dcce91392c22ab16ea36> { // PlaceHolder Structure
};

typedef struct <lambda_2cc53f568c5a2bb6f192f930a45d44ea> <lambda_2cc53f568c5a2bb6f192f930a45d44ea>, *P<lambda_2cc53f568c5a2bb6f192f930a45d44ea>;

struct <lambda_2cc53f568c5a2bb6f192f930a45d44ea> { // PlaceHolder Structure
};

typedef struct EHExceptionRecord EHExceptionRecord, *PEHExceptionRecord;

struct EHExceptionRecord { // PlaceHolder Structure
};

typedef struct <lambda_8e746cf0007f6ed984d6f78af1fec997> <lambda_8e746cf0007f6ed984d6f78af1fec997>, *P<lambda_8e746cf0007f6ed984d6f78af1fec997>;

struct <lambda_8e746cf0007f6ed984d6f78af1fec997> { // PlaceHolder Structure
};

typedef struct <lambda_c2ffc0b7726aa6be21d5f0026187e748> <lambda_c2ffc0b7726aa6be21d5f0026187e748>, *P<lambda_c2ffc0b7726aa6be21d5f0026187e748>;

struct <lambda_c2ffc0b7726aa6be21d5f0026187e748> { // PlaceHolder Structure
};

typedef struct <lambda_b8d4b9c228a6ecc3f80208dbb4b4a104> <lambda_b8d4b9c228a6ecc3f80208dbb4b4a104>, *P<lambda_b8d4b9c228a6ecc3f80208dbb4b4a104>;

struct <lambda_b8d4b9c228a6ecc3f80208dbb4b4a104> { // PlaceHolder Structure
};

typedef enum __acrt_fp_class {
} __acrt_fp_class;

typedef struct __crt_signal_action_t __crt_signal_action_t, *P__crt_signal_action_t;

struct __crt_signal_action_t { // PlaceHolder Structure
};

typedef struct <lambda_18ed0c0b38a6dc0daf1e7ac6d6adf05e> <lambda_18ed0c0b38a6dc0daf1e7ac6d6adf05e>, *P<lambda_18ed0c0b38a6dc0daf1e7ac6d6adf05e>;

struct <lambda_18ed0c0b38a6dc0daf1e7ac6d6adf05e> { // PlaceHolder Structure
};

typedef struct __crt_locale_data __crt_locale_data, *P__crt_locale_data;

struct __crt_locale_data { // PlaceHolder Structure
};

typedef struct <lambda_fb385d3da700c9147fc39e65dd577a8c> <lambda_fb385d3da700c9147fc39e65dd577a8c>, *P<lambda_fb385d3da700c9147fc39e65dd577a8c>;

struct <lambda_fb385d3da700c9147fc39e65dd577a8c> { // PlaceHolder Structure
};

typedef struct <lambda_22ebabd17bc4fa466a2aca6d8deb888d> <lambda_22ebabd17bc4fa466a2aca6d8deb888d>, *P<lambda_22ebabd17bc4fa466a2aca6d8deb888d>;

struct <lambda_22ebabd17bc4fa466a2aca6d8deb888d> { // PlaceHolder Structure
};

typedef struct <lambda_a7e850c220f1c8d1e6efeecdedd162c6> <lambda_a7e850c220f1c8d1e6efeecdedd162c6>, *P<lambda_a7e850c220f1c8d1e6efeecdedd162c6>;

struct <lambda_a7e850c220f1c8d1e6efeecdedd162c6> { // PlaceHolder Structure
};

typedef struct <lambda_ab61a845afdef5b7c387490eaf3616ee> <lambda_ab61a845afdef5b7c387490eaf3616ee>, *P<lambda_ab61a845afdef5b7c387490eaf3616ee>;

struct <lambda_ab61a845afdef5b7c387490eaf3616ee> { // PlaceHolder Structure
};

typedef struct <lambda_207f2d024fc103971653565357d6cd41> <lambda_207f2d024fc103971653565357d6cd41>, *P<lambda_207f2d024fc103971653565357d6cd41>;

struct <lambda_207f2d024fc103971653565357d6cd41> { // PlaceHolder Structure
};

typedef struct <lambda_f03950bc5685219e0bcd2087efbe011e> <lambda_f03950bc5685219e0bcd2087efbe011e>, *P<lambda_f03950bc5685219e0bcd2087efbe011e>;

struct <lambda_f03950bc5685219e0bcd2087efbe011e> { // PlaceHolder Structure
};

typedef struct <lambda_6affb1475c98b40b75cdec977db92e3c> <lambda_6affb1475c98b40b75cdec977db92e3c>, *P<lambda_6affb1475c98b40b75cdec977db92e3c>;

struct <lambda_6affb1475c98b40b75cdec977db92e3c> { // PlaceHolder Structure
};

typedef struct __crt_seh_guarded_call<void> __crt_seh_guarded_call<void>, *P__crt_seh_guarded_call<void>;

struct __crt_seh_guarded_call<void> { // PlaceHolder Structure
};

typedef struct <lambda_38edbb1296d33220d7e4dd0ed76b244a> <lambda_38edbb1296d33220d7e4dd0ed76b244a>, *P<lambda_38edbb1296d33220d7e4dd0ed76b244a>;

struct <lambda_38edbb1296d33220d7e4dd0ed76b244a> { // PlaceHolder Structure
};

typedef struct <lambda_39ca0ed439415581b5b15c265174cece> <lambda_39ca0ed439415581b5b15c265174cece>, *P<lambda_39ca0ed439415581b5b15c265174cece>;

struct <lambda_39ca0ed439415581b5b15c265174cece> { // PlaceHolder Structure
};

typedef struct _Init_atexit _Init_atexit, *P_Init_atexit;

struct _Init_atexit { // PlaceHolder Structure
};

typedef struct <lambda_15ade71b0218206bbe3333a0c9b79046> <lambda_15ade71b0218206bbe3333a0c9b79046>, *P<lambda_15ade71b0218206bbe3333a0c9b79046>;

struct <lambda_15ade71b0218206bbe3333a0c9b79046> { // PlaceHolder Structure
};

typedef struct <lambda_2866be3712abc81a800a822484c830d8> <lambda_2866be3712abc81a800a822484c830d8>, *P<lambda_2866be3712abc81a800a822484c830d8>;

struct <lambda_2866be3712abc81a800a822484c830d8> { // PlaceHolder Structure
};

typedef struct _s_CatchableType _s_CatchableType, *P_s_CatchableType;

struct _s_CatchableType { // PlaceHolder Structure
};

typedef struct __crt_stdio_stream __crt_stdio_stream, *P__crt_stdio_stream;

struct __crt_stdio_stream { // PlaceHolder Structure
};

typedef struct <lambda_69a2805e680e0e292e8ba93315fe43a8> <lambda_69a2805e680e0e292e8ba93315fe43a8>, *P<lambda_69a2805e680e0e292e8ba93315fe43a8>;

struct <lambda_69a2805e680e0e292e8ba93315fe43a8> { // PlaceHolder Structure
};

typedef struct __crt_multibyte_data __crt_multibyte_data, *P__crt_multibyte_data;

struct __crt_multibyte_data { // PlaceHolder Structure
};

typedef struct __crt_seh_guarded_call<int> __crt_seh_guarded_call<int>, *P__crt_seh_guarded_call<int>;

struct __crt_seh_guarded_call<int> { // PlaceHolder Structure
};

typedef struct <lambda_da44e0f8b0f19ba52fefafb335991732> <lambda_da44e0f8b0f19ba52fefafb335991732>, *P<lambda_da44e0f8b0f19ba52fefafb335991732>;

struct <lambda_da44e0f8b0f19ba52fefafb335991732> { // PlaceHolder Structure
};

typedef struct <lambda_5ce1d447e08cb34b2473517608e21441> <lambda_5ce1d447e08cb34b2473517608e21441>, *P<lambda_5ce1d447e08cb34b2473517608e21441>;

struct <lambda_5ce1d447e08cb34b2473517608e21441> { // PlaceHolder Structure
};

typedef struct <lambda_af42a3ee9806e9a7305d451646e05244> <lambda_af42a3ee9806e9a7305d451646e05244>, *P<lambda_af42a3ee9806e9a7305d451646e05244>;

struct <lambda_af42a3ee9806e9a7305d451646e05244> { // PlaceHolder Structure
};

typedef struct __acrt_ptd __acrt_ptd, *P__acrt_ptd;

struct __acrt_ptd { // PlaceHolder Structure
};

typedef struct <lambda_03fcd07e894ec930e3f35da366ca99d6> <lambda_03fcd07e894ec930e3f35da366ca99d6>, *P<lambda_03fcd07e894ec930e3f35da366ca99d6>;

struct <lambda_03fcd07e894ec930e3f35da366ca99d6> { // PlaceHolder Structure
};

typedef struct <lambda_e25ca0880e6ef98be67edffd8c599615> <lambda_e25ca0880e6ef98be67edffd8c599615>, *P<lambda_e25ca0880e6ef98be67edffd8c599615>;

struct <lambda_e25ca0880e6ef98be67edffd8c599615> { // PlaceHolder Structure
};

typedef struct EHRegistrationNode EHRegistrationNode, *PEHRegistrationNode;

struct EHRegistrationNode { // PlaceHolder Structure
};

typedef struct <lambda_e5124f882df8998aaf41531e079ba474> <lambda_e5124f882df8998aaf41531e079ba474>, *P<lambda_e5124f882df8998aaf41531e079ba474>;

struct <lambda_e5124f882df8998aaf41531e079ba474> { // PlaceHolder Structure
};

typedef struct <lambda_d734a73e0f649ebd9d9b0eca0b8ca86a> <lambda_d734a73e0f649ebd9d9b0eca0b8ca86a>, *P<lambda_d734a73e0f649ebd9d9b0eca0b8ca86a>;

struct <lambda_d734a73e0f649ebd9d9b0eca0b8ca86a> { // PlaceHolder Structure
};

typedef struct <lambda_46720907175c18b6c9d2717bc0d2d362> <lambda_46720907175c18b6c9d2717bc0d2d362>, *P<lambda_46720907175c18b6c9d2717bc0d2d362>;

struct <lambda_46720907175c18b6c9d2717bc0d2d362> { // PlaceHolder Structure
};

typedef enum _EXCEPTION_DISPOSITION {
} _EXCEPTION_DISPOSITION;

typedef struct <lambda_9048902d66e8d99359bc9897bbb930a8> <lambda_9048902d66e8d99359bc9897bbb930a8>, *P<lambda_9048902d66e8d99359bc9897bbb930a8>;

struct <lambda_9048902d66e8d99359bc9897bbb930a8> { // PlaceHolder Structure
};

typedef struct <lambda_608742c3c92a14382c1684fc64f96c88> <lambda_608742c3c92a14382c1684fc64f96c88>, *P<lambda_608742c3c92a14382c1684fc64f96c88>;

struct <lambda_608742c3c92a14382c1684fc64f96c88> { // PlaceHolder Structure
};

typedef enum module_id {
} module_id;

typedef enum function_id {
} function_id;

typedef struct write_result write_result, *Pwrite_result;

struct write_result { // PlaceHolder Structure
};

typedef struct formatting_buffer formatting_buffer, *Pformatting_buffer;

struct formatting_buffer { // PlaceHolder Structure
};

typedef enum length_modifier {
} length_modifier;

typedef struct c_string_character_source<wchar_t> c_string_character_source<wchar_t>, *Pc_string_character_source<wchar_t>;

struct c_string_character_source<wchar_t> { // PlaceHolder Structure
};

typedef int (*_onexit_t)(void);




undefined4 FUN_004021e0(undefined4 param_1,undefined4 param_2,undefined4 param_3);
void __cdecl thunk_FUN_00403ce0(uint param_1);
void __cdecl FUN_004024c0(undefined4 param_1);
void __cdecl FUN_004024d0(undefined4 *param_1,undefined4 *param_2);
undefined4 __cdecl FUN_004024f0(void *param_1,undefined4 *param_2,ushort *param_3,undefined1 *param_4);
undefined4 __cdecl FUN_004025d0(void *param_1,undefined4 *param_2,ushort *param_3,uint *param_4);
undefined4 __cdecl FUN_004026b0(void *param_1,undefined4 *param_2,ushort *param_3,undefined4 *param_4);
undefined4 __cdecl FUN_00402790(void *param_1,undefined4 *param_2,ushort *param_3,uint *param_4);
void __cdecl FUN_00402870(int param_1);
void __cdecl FUN_00402890(int param_1);
void __cdecl FUN_004028b0(int param_1);
void __thiscall FUN_004028d0(void *this,undefined1 *param_1,undefined1 *param_2);
void __thiscall FUN_00402940(void *this,undefined2 *param_1,undefined2 *param_2);
void __cdecl FUN_004029b0(undefined4 *param_1,undefined4 *param_2,undefined4 *param_3);
void * __cdecl FUN_00402a40(void *param_1,undefined4 *param_2);
void __fastcall FUN_00402ab0(undefined4 *param_1);
void __cdecl FUN_00402cb0(undefined4 *param_1,undefined4 param_2);
void __cdecl FUN_00402d40(undefined4 *param_1,uint param_2,undefined4 param_3,uint param_4,uint param_5,uint param_6,uint param_7,undefined4 param_8);
void __cdecl FUN_00402ea0(undefined4 *param_1,uint param_2,undefined4 param_3,undefined4 param_4);
int * __fastcall FUN_00402f60(int *param_1);
int * __fastcall FUN_00402f80(int *param_1);
int * __fastcall FUN_00402fa0(int *param_1);
int * __fastcall FUN_00402fc0(int *param_1);
undefined4 __thiscall FUN_00402fe0(void *this,undefined4 param_1);
undefined4 __thiscall FUN_00403030(void *this,undefined4 param_1);
undefined4 __thiscall FUN_00403080(void *this,undefined4 param_1);
undefined4 __thiscall FUN_004030d0(void *this,undefined4 param_1);
undefined4 * __thiscall FUN_00403120(void *this,byte param_1,byte param_2);
int * __thiscall FUN_00403150(void *this,int param_1,int param_2);
void * __thiscall FUN_00403170(void *this,undefined4 param_1,undefined4 param_2,undefined4 param_3,undefined4 param_4);
undefined4 * __thiscall FUN_00403190(void *this,undefined4 param_1,undefined4 param_2,undefined4 param_3,undefined4 param_4);
undefined4 * __thiscall FUN_004031e0(void *this,undefined4 *param_1);
int * __thiscall FUN_00403230(void *this,int *param_1);
int * __thiscall FUN_00403250(void *this,uint param_1);
size_t * __thiscall FUN_004032c0(void *this,size_t param_1,byte param_2);
int * __thiscall FUN_00403320(void *this,char *param_1);
int * __thiscall FUN_00403350(void *this,undefined1 *param_1,int param_2);
int * __thiscall FUN_00403370(void *this,int *param_1);
int * __thiscall FUN_00403390(void *this,int param_1,ushort param_2);
int * __thiscall FUN_00403400(void *this,short *param_1);
undefined4 * __fastcall FUN_00403460(undefined4 *param_1);
void __fastcall FUN_00403490(int param_1);
void __fastcall FUN_004034c0(int param_1);
void __fastcall FUN_004034f0(int param_1);
void __fastcall FUN_00403520(int param_1);
void __fastcall FUN_00403540(int param_1);
uint * __thiscall FUN_00403570(void *this,uint *param_1);
undefined1 * __thiscall FUN_00403600(void *this,uint param_1);
int __thiscall FUN_00403620(void *this,int param_1);
void * __cdecl FUN_00403630(void *param_1,int *param_2,int *param_3);
undefined4 FUN_00403690(char *param_1);
uint * __thiscall FUN_004036e0(void *this,int *param_1);
uint * __thiscall FUN_00403790(void *this,undefined1 param_1);
void __cdecl guard_check_icall(void);
uint __cdecl FUN_00403860(uint param_1,undefined4 *param_2);
void __cdecl FUN_00403880(uint *param_1,uint param_2);
void FUN_004038b0(int param_1);
void FUN_004038c0(int param_1);
uint __cdecl FUN_004038d0(undefined1 param_1,char *param_2,void *param_3);
uint __cdecl FUN_00403950(uint param_1,undefined1 *param_2,void *param_3,undefined4 param_4,undefined4 param_5,ushort param_6,char param_7,byte param_8);
uint __cdecl FUN_00403a90(char *param_1,char *param_2,void *param_3);
uint __cdecl FUN_00403b20(uint param_1,int param_2,undefined1 *param_3,void *param_4,undefined4 param_5,undefined4 param_6,ushort param_7,char param_8,byte param_9);
undefined4 __cdecl FUN_00403c60(void *param_1,undefined4 *param_2,ushort *param_3);
void __cdecl FUN_00403ce0(uint param_1);
uint __cdecl FUN_00403d20(undefined4 param_1,uint param_2,int param_3);
void FUN_00403df0(int param_1);
void __fastcall FUN_00403e10(int *param_1);
int __thiscall FUN_004048c0(void *this,short param_1,uint param_2);
void * __cdecl FUN_00404900(void *param_1,uint param_2,int param_3);
void * __cdecl FUN_00404a40(void *param_1,uint param_2);
void * __cdecl FUN_00404b00(void *param_1,uint param_2,uint param_3,int param_4);
void FUN_00404b90(int param_1);
int __thiscall FUN_00404ba0(void *this,undefined4 *param_1);
undefined4 __cdecl FUN_00404d10(LPBYTE param_1);
undefined4 __fastcall FUN_00404d80(int param_1);
undefined4 __fastcall FUN_00404d90(undefined4 *param_1);
undefined1 FUN_00404da0(void);
void __thiscall FUN_00404dc0(void *this,undefined4 *param_1,uint param_2);
int __cdecl FUN_00404df0(int param_1,uint param_2,uint param_3);
void __cdecl FUN_00404e30(int param_1);
void __cdecl FUN_00404e60(int *param_1);
void * __cdecl FUN_00404f60(void *param_1,int param_2);
int __thiscall FUN_00404fc0(void *this,int param_1);
int __thiscall FUN_00404fd0(void *this,int param_1);
int __thiscall FUN_00404fe0(void *this,int param_1);
int __thiscall FUN_00404ff0(void *this,int param_1);
void * __cdecl FUN_00405000(void *param_1,int *param_2,ushort param_3,char param_4,byte param_5);
void __cdecl FUN_00405090(void *param_1,char *param_2,ushort *param_3,short *param_4,char *param_5,ushort *param_6,undefined4 param_7,undefined1 *param_8);
void __cdecl FUN_004051f0(void *param_1);
void __fastcall FUN_00405250(int *param_1);
void __fastcall FUN_00405280(int *param_1);
void __fastcall FUN_004052b0(int *param_1);
void __fastcall FUN_004052e0(int *param_1);
void __thiscall FUN_00405310(void *this,uint param_1,uint param_2,int param_3);
void __thiscall FUN_004053a0(void *this,uint param_1,int param_2,int param_3);
void __thiscall FUN_00405430(void *this,uint param_1);
undefined4 * __thiscall FUN_004054e0(void *this,undefined4 *param_1,undefined4 *param_2);
ushort * __cdecl FUN_004057d0(ushort *param_1,byte *param_2);
int __cdecl FUN_00405860(byte *param_1);
undefined * FUN_004058a0(void);
undefined * FUN_004058b0(void);
void __cdecl FUN_004058c0(int param_1);
void __cdecl FUN_004058f0(uint *param_1,uint param_2,uint param_3,uint param_4);
undefined4 __cdecl FUN_00405b20(int param_1,uint *param_2);
void __cdecl FUN_00405b50(int param_1);
undefined4 FUN_00405b70(void);
void __cdecl FUN_00405c20(int param_1,uint param_2,int param_3);
int __cdecl FUN_00405c60(int param_1,uint param_2);
int __cdecl FUN_00405d20(uint *param_1,undefined4 *param_2,uint param_3,uint param_4);
int __cdecl FUN_00406080(int param_1);
void __cdecl FUN_004063c0(int param_1,uint param_2);
undefined4 __cdecl FUN_004063f0(int *param_1);
int __cdecl FUN_00406440(uint *param_1,uint param_2);
bool __cdecl FUN_00406650(int param_1,uint param_2);
undefined4 * __cdecl FUN_004067a0(uint *param_1,uint param_2);
int __cdecl FUN_00406bb0(uint *param_1,uint param_2);
void __cdecl FUN_00406da0(int param_1);
undefined4 * __cdecl FUN_004073f0(uint param_1);
char __cdecl FUN_004076b0(int *param_1,int param_2);
void __cdecl FUN_00407f40(int *param_1);
undefined4 __cdecl FUN_00408130(int param_1);
char * __cdecl FUN_00408180(int param_1,uint param_2);
uint __cdecl FUN_00408310(int *param_1,uint *param_2,uint param_3);
void __cdecl thunk_FUN_00408660(int param_1);
void __cdecl FUN_004083a0(int *param_1,undefined1 *param_2,int param_3,int param_4);
void __cdecl FUN_004085c0(int param_1,undefined1 *param_2,int param_3,ushort param_4);
void __cdecl FUN_00408660(int param_1);
uint __cdecl FUN_004086e0(uint param_1,int param_2);
void __cdecl FUN_00408710(int param_1);
void __cdecl FUN_00408770(int param_1);
void __cdecl FUN_00408850(int param_1,int *param_2);
void __cdecl FUN_00408a70(int param_1,int param_2,int param_3);
void __cdecl FUN_00408ea0(int param_1,undefined1 *param_2,int param_3,int param_4);
undefined4 __cdecl FUN_00408f30(int param_1);
void __cdecl FUN_00408fa0(int param_1,int *param_2);
void __cdecl FUN_004091c0(int param_1,int param_2,int param_3);
void __cdecl FUN_00409240(int param_1);
void __cdecl FUN_004092d0(int param_1,int param_2,int param_3);
void __cdecl FUN_004093a0(int param_1,ushort *param_2,int param_3);
void __cdecl FUN_004094a0(int param_1,int param_2,int param_3,int param_4);
void __cdecl FUN_004096d0(int param_1,int param_2,int param_3);
uint __cdecl FUN_00409c30(uint param_1,byte *param_2,uint param_3);
uint __cdecl FUN_00409ea0(uint param_1,uint *param_2,uint param_3);
UINT FUN_0040a21c(void);
void entry(void);
void __cdecl FUN_0040a3a2(uint param_1);
_IMAGE_SECTION_HEADER * __cdecl find_pe_section(uchar *param_1,uint param_2);
undefined4 ___scrt_acquire_startup_lock(void);
uint __cdecl ___scrt_initialize_crt(int param_1);
undefined4 __cdecl ___scrt_initialize_onexit_tables(int param_1);
uint __cdecl ___scrt_is_nonwritable_in_current_image(int param_1);
int __cdecl ___scrt_release_startup_lock(char param_1);
undefined4 __cdecl ___scrt_uninitialize_crt(char param_1,char param_2);
_onexit_t __cdecl __onexit(_onexit_t _Func);
int __cdecl _atexit(_func_4879 *param_1);
void FUN_0040a628(void);
void FUN_0040a6aa(void);
void FUN_0040a6c6(int *param_1);
void __cdecl FUN_0040a710(int *param_1);
void FUN_0040a762(void);
void __cdecl __Init_thread_wait(DWORD param_1);
longlong __allmul(uint param_1,int param_2,uint param_3,int param_4);
uint __alloca_probe_16(void);
uint __alloca_probe_8(void);
undefined8 __aulldiv(uint param_1,uint param_2,uint param_3,uint param_4);
undefined8 __aullrem(uint param_1,uint param_2,uint param_3,uint param_4);
void __alloca_probe(void);
undefined4 * __thiscall FUN_0040a97d(void *this,byte param_1);
undefined8 __alldiv(uint param_1,uint param_2,uint param_3,uint param_4);
uint ___get_entropy(void);
void __cdecl ___security_init_cookie(void);
undefined4 FUN_0040aae2(void);
undefined4 FUN_0040aae5(void);
undefined4 FUN_0040aae9(void);
void FUN_0040aaef(void);
undefined1 FUN_0040aafb(void);
void FUN_0040aafe(void);
void FUN_0040ab1f(void);
bool FUN_0040ab3c(void);
undefined * FUN_0040ab48(void);
undefined * FUN_0040ab4e(void);
void ___scrt_fastfail(void);
WORD ___scrt_get_show_window_mode(void);
undefined4 thunk_FUN_0040aae2(void);
uint FUN_0040aca4(void);
void FUN_0040ace7(void);
undefined4 lpTopLevelExceptionFilter_0040acf3(int *param_1);
void FUN_0040ad34(void);
void FUN_0040ad3c(void);
void FUN_0040ad68(void);
void __cdecl __SEH_prolog4(undefined4 param_1,int param_2);
undefined4 ___isa_available_init(void);
bool ___scrt_is_ucrt_dll_in_use(void);
void __fastcall __security_check_cookie(int param_1);
void __cdecl ___raise_securityfailure(_EXCEPTION_POINTERS *param_1);
void __cdecl ___report_gsfailure(void);
undefined4 __fastcall FUN_0040b0d3(undefined4 param_1);
int FUN_0040b100(void);
exception * __thiscall std::exception::exception(exception *this,exception *param_1);
undefined4 * __thiscall FUN_0040b153(void *this,byte param_1);
char * __fastcall FUN_0040b180(int param_1);
void __fastcall FUN_0040b18d(int param_1);
void FUN_0040b1be(void);
void __fastcall FUN_0040b1e5(int param_1);
void __cdecl FUN_0040b21a(LPCRITICAL_SECTION param_1);
void __cdecl __Mtxinit(_Rmtx *param_1);
undefined4 __cdecl ___crtInitializeCriticalSectionEx(LPCRITICAL_SECTION param_1,DWORD param_2,undefined4 param_3);
void __thiscall _Init_atexit::~_Init_atexit(_Init_atexit *this);
void __cdecl FUN_0040b591(int param_1);
undefined4 * __thiscall FUN_0040b5af(void *this,undefined4 *param_1);
void __fastcall FUN_0040b5f7(int *param_1);
undefined4 __fastcall FUN_0040b633(int param_1);
__acrt_ptd * __fastcall FUN_0040b65c(undefined4 *param_1);
int __fastcall FUN_0040b6a2(int *param_1);
void __cdecl ___acrt_call_reportfault(int param_1,DWORD param_2,DWORD param_3);
void __cdecl FUN_0040b7f8(undefined4 param_1);
void __cdecl FUN_0040b807(wchar_t *param_1,wchar_t *param_2,wchar_t *param_3,uint param_4,uintptr_t param_5);
void __cdecl FUN_0040b83e(wchar_t *param_1,wchar_t *param_2,wchar_t *param_3,uint param_4,uintptr_t param_5,int *param_6);
void FUN_0040b8bb(void);
void __cdecl __invoke_watson(wchar_t *param_1,wchar_t *param_2,wchar_t *param_3,uint param_4,uintptr_t param_5);
void FUN_0040b900(uint param_1,uint param_2);
void __cdecl thunk_FUN_00410fd0(LPVOID param_1);
void FUN_0040b920(SIZE_T param_1);
int * __thiscall FUN_0040b92b(void *this,int *param_1);
ulonglong __cdecl FUN_0040b9b0(uint *param_1,uint *param_2);
void __thiscall __crt_strtox::c_string_character_source<wchar_t>::unget(c_string_character_source<wchar_t> *this,wchar_t param_1);
uint __fastcall FUN_0040beb5(int *param_1);
ushort __cdecl ___acrt_locale_get_ctype_array_value(int param_1,int param_2,ushort param_3);
errno_t __cdecl _memcpy_s(void *_Dst,rsize_t _DstSize,void *_Src,rsize_t _MaxCount);
undefined4 __cdecl FUN_0040bf80(int param_1,uint param_2);
float10 __cdecl FUN_0040c050(uint param_1,uint param_2,int *param_3);
undefined4 __cdecl FUN_0040c160(int param_1,uint param_2);
uint * __cdecl FUN_0040c1f0(uint param_1,int param_2,uint param_3);
uint __cdecl FUN_0040c26f(uint param_1);
void __cdecl FUN_0040c2ce(uint param_1,int param_2);
__acrt_ptd * FUN_0040c2f2(void);
__acrt_ptd * FUN_0040c307(void);
bool __cdecl FUN_0040c31c(byte param_1,uint param_2);
void __fastcall FUN_0040c350(int *param_1);
undefined * __cdecl FUN_0040c473(int param_1);
void __cdecl __lock_file(FILE *_File);
void __cdecl __unlock_file(FILE *_File);
undefined4 operator()<>(undefined4 *param_1,undefined4 *param_2);
void FUN_0040c546(void);
uint __thiscall __crt_stdio_output::formatting_buffer::count<char>(formatting_buffer *this);
uint __fastcall FUN_0040c56a(int param_1);
bool __thiscall FUN_0040c583(void *this,uint param_1,int param_2);
bool __thiscall FUN_0040c603(void *this,uint param_1,int param_2);
bool __cdecl __crt_stdio_output::is_wide_character_specifier<wchar_t>(__uint64 param_1,wchar_t param_2,length_modifier param_3);
uint __cdecl FUN_0040c6d2(int *param_1,wchar_t *param_2,undefined4 *param_3,uint param_4,byte param_5);
char * __thiscall __crt_stdio_output::formatting_buffer::scratch_data<char>(formatting_buffer *this);
uint __fastcall FUN_0040ccd4(void *param_1);
uint __thiscall FUN_0040ce66(void *this,byte param_1);
uint __thiscall FUN_0040cff8(void *this,byte param_1);
void __thiscall FUN_0040d18a(void *this,uint param_1);
void __thiscall FUN_0040d1fb(void *this,uint param_1,byte param_2);
void __thiscall FUN_0040d290(void *this,uint param_1,byte param_2);
void __thiscall FUN_0040d31b(void *this,uint param_1,uint param_2);
void __thiscall FUN_0040d39b(void *this,undefined4 param_1,undefined4 param_2,byte param_3);
void __thiscall FUN_0040d440(void *this,uint param_1,uint param_2,byte param_3);
undefined4 * __thiscall FUN_0040d4d2(void *this,undefined4 *param_1,undefined4 param_2,undefined4 param_3,undefined4 param_4,undefined4 param_5,undefined4 param_6);
void __fastcall FUN_0040d53e(int param_1);
undefined4 * __thiscall FUN_0040d558(void *this,undefined4 *param_1);
void __fastcall FUN_0040d57c(undefined4 *param_1);
void __cdecl FUN_0040d618(char *param_1,int *param_2);
undefined1 FUN_0040d682(int param_1,byte param_2);
void __cdecl FUN_0040d6bc(byte *param_1,int *param_2);
undefined4 __thiscall FUN_0040d71e(void *this,uint *param_1);
undefined4 __fastcall FUN_0040d798(__uint64 *param_1);
uint __fastcall FUN_0040d9a8(__uint64 *param_1);
void __fastcall FUN_0040db32(__uint64 *param_1);
uint __cdecl __crt_stdio_output::to_integer_size(length_modifier param_1);
undefined4 __fastcall FUN_0040dfcd(__uint64 *param_1);
undefined4 __fastcall FUN_0040e041(uint *param_1);
undefined4 __fastcall FUN_0040e20e(__uint64 *param_1);
uint __fastcall FUN_0040e2b3(int param_1);
void __fastcall FUN_0040e338(void *param_1);
void __fastcall FUN_0040e355(void *param_1);
undefined4 __fastcall FUN_0040e36b(undefined4 *param_1);
int __thiscall FUN_0040e3e0(void *this,int param_1);
bool __thiscall FUN_0040e4a6(void *this,int *param_1);
void __thiscall FUN_0040e4d7(void *this,WCHAR param_1,int *param_2,int *param_3);
bool __thiscall FUN_0040e4f9(void *this,WCHAR param_1,int *param_2);
void __thiscall write_string(void *this,WCHAR *param_1,int param_2,int *param_3,int *param_4);
void __thiscall FUN_0040e562(void *this,WCHAR *param_1,int param_2,int *param_3,int *param_4);
undefined4 __cdecl FUN_0040e5e4(undefined4 param_1,undefined4 param_2,int param_3,int param_4,undefined4 *param_5,undefined4 param_6);
undefined4 __cdecl FUN_0040e688(FILE *param_1,int *param_2);
void FUN_0040e717(void);
undefined4 __cdecl FUN_0040e71f(FILE *param_1,int *param_2);
undefined4 __cdecl FUN_0040e7ad(FILE *param_1);
int __cdecl _ferror(FILE *_File);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_0040e889(void);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_0040e935(void);
undefined4 __cdecl FUN_0040e941(char param_1);
uint __cdecl FUN_0040e98d(int param_1,int *param_2);
uint __cdecl FUN_0040e9be(uint param_1);
undefined4 __cdecl FUN_0040e9e1(FILE *param_1,int *param_2);
undefined4 __cdecl FUN_0040ea4a(FILE *param_1);
int __cdecl __flushall(void);
uint __cdecl FUN_0040eab8(byte param_1,FILE *param_2,int *param_3);
uint __cdecl FUN_0040eaf0(uint param_1);
uint FUN_0040ebc0(void);
uint __cdecl FUN_0040ece0(uint param_1,uint param_2);
uint __cdecl FUN_0040f070(uint param_1);
undefined4 __cdecl FUN_0040f170(uint *param_1,uint param_2,uint param_3);
void FUN_0040f1dc(void);
undefined4 __cdecl FUN_0040f220(uint param_1,undefined4 param_2);
undefined4 FUN_0040f366(void);
void __cdecl FUN_0040f36c(undefined4 param_1);
bool FUN_0040f380(void);
void __cdecl FUN_0040f3a0(undefined4 param_1);
undefined4 __cdecl FUN_0040f3b0(undefined4 param_1);
void __cdecl FUN_0040f3f0(uint param_1);
int __cdecl FUN_0040f416(int param_1);
void __cdecl FUN_0040f54c(short *param_1,undefined4 *param_2,short *param_3,int *param_4,int *param_5);
LPVOID __cdecl ___acrt_allocate_buffer_for_argv(uint param_1,uint param_2,uint param_3);
void __cdecl FUN_0040f73c(int param_1);
undefined4 FUN_0040f747(void);
undefined4 * __cdecl FUN_0040f79c(short *param_1);
void __cdecl free_environment<>(undefined4 *param_1);
void __cdecl uninitialize_environment_internal<>(undefined4 *param_1);
void __cdecl uninitialize_environment_internal<>(undefined4 *param_1);
void FUN_0040f924(void);
undefined4 thunk_FUN_0040f747(void);
ushort * FUN_0040f97a(void);
void __cdecl FUN_0040f9c5(undefined4 *param_1,undefined4 *param_2);
int __cdecl __initterm_e(undefined4 *param_1,undefined4 *param_2);
void operator()<>(int *param_1,undefined4 *param_2);
void FUN_0040fa5f(void);
uint __cdecl FUN_0040fa6b(uint param_1);
_func_void_void_ptr_ulong_void_ptr * __cdecl __crt_fast_encode_pointer<>(_func_void_void_ptr_ulong_void_ptr *param_1);
void __fastcall FUN_0040faa5(undefined4 *param_1);
void __cdecl FUN_0040fb8d(UINT param_1,undefined4 param_2,int param_3);
void FUN_0040fc4b(UINT param_1,char param_2);
uint FUN_0040fc79(void);
void __cdecl FUN_0040fcbb(undefined4 param_1);
void __cdecl FUN_0040fd3d(undefined4 param_1);
void FUN_0040fd5b(void);
void __cdecl FUN_0040fd6a(UINT param_1);
void __cdecl __register_thread_local_exe_atexit_callback(_func_void_void_ptr_ulong_void_ptr *param_1);
void __cdecl FUN_0040fda6(UINT param_1);
errno_t __cdecl __set_fmode(int _Mode);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_0040fe5b(void);
undefined4 FUN_0040fe67(void);
void ___acrt_uninitialize_locale(void);
int __cdecl __configthreadlocale(int _Flag);
undefined4 FUN_0040ff00(void);
undefined4 __cdecl __set_new_mode(int param_1);
undefined * FUN_0040ff3f(void);
int __thiscall __crt_seh_guarded_call<int>::operator()<>(__crt_seh_guarded_call<int> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_0040ff94(void);
int __thiscall __crt_seh_guarded_call<int>::operator()<>(__crt_seh_guarded_call<int> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_0040ffef(void);
undefined4 __fastcall FUN_0040fffb(undefined4 *param_1);
int __thiscall <>::operator()(<> *this);
void __crt_atexit(void);
void FUN_004101fe(void);
undefined4 __cdecl __initialize_onexit_table(int *param_1);
void __register_onexit_function(void);
undefined1 __cdecl uninitialize_allocated_memory(void);
void __thiscall <>::operator()(<> *this,__crt_multibyte_data **param_1);
void ___acrt_initialize(void);
undefined1 __cdecl ___acrt_uninitialize(char param_1);
void FUN_004103d5(void);
void __cdecl ___acrt_lock(int param_1);
undefined4 FUN_00410469(void);
void __cdecl ___acrt_unlock(int param_1);
void FUN_004104c0(LPVOID param_1,uint param_2);
size_t __cdecl _strcspn(char *_Str,char *_Control);
void __cdecl FUN_00410770(char *param_1,int param_2);
undefined4 __cdecl FUN_00410790(short *param_1,int param_2,int param_3);
uint __cdecl FUN_00410830(short *param_1,uint param_2);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_00410a4b(void);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_00410ab6(void);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_00410b0b(void);
void __thiscall __crt_seh_guarded_call<void>::operator()<>(__crt_seh_guarded_call<void> *this,<> *param_1,<> *param_2,<> *param_3);
void FUN_00410b65(void);
void __cdecl construct_ptd(__acrt_ptd *param_1,__crt_locale_data **param_2);
void destroy_fls(void *param_1);
void __cdecl destroy_ptd(__acrt_ptd *param_1);
__acrt_ptd * FUN_00410cf8(void);
void __cdecl replace_current_thread_locale_nolock(__acrt_ptd *param_1,__crt_locale_data *param_2);
void FUN_00410deb(void);
void FUN_00410df9(void);
__acrt_ptd * FUN_00410e3c(void);
__acrt_ptd * __cdecl FUN_00410ec8(undefined4 param_1,int param_2);
undefined4 FUN_00410f47(void);
LPVOID __cdecl FUN_00410f70(uint param_1,uint param_2);
void __cdecl FUN_00410fd0(LPVOID param_1);
LPVOID __cdecl FUN_00411020(SIZE_T param_1);
void __cdecl FUN_00411071(int param_1,int *param_2);
void __cdecl FUN_0041109e(int param_1,int *param_2,int param_3);
void __cdecl FUN_004110cf(int param_1,int *param_2);
void __cdecl FUN_004110fc(int param_1,int *param_2,int param_3);
void FUN_00411130(void);
void __cdecl FUN_00411140(uint param_1,int param_2,undefined8 param_3,double param_4,uint param_5);
bool __cdecl FUN_00411280(uint param_1,double *param_2,uint param_3);
void __cdecl FUN_004115b0(uint *param_1,uint *param_2,uint param_3,int param_4,uint *param_5,uint *param_6);
void __cdecl FUN_004115e0(uint *param_1,uint *param_2,uint param_3,int param_4,uint *param_5,uint *param_6,int param_7);
void __cdecl FUN_00411910(int param_1);
float10 __cdecl FUN_00411950(int param_1,int param_2,undefined4 param_3,undefined4 param_4,undefined4 param_5,undefined4 param_6,undefined4 param_7,undefined4 param_8);
void __cdecl FUN_00411a50(uint param_1);
int FUN_00411b30(void);
int FUN_00411b50(void);
void FUN_00411b80(void);
int FUN_00411be0(void);
bool __cdecl FUN_00411bf2(char *param_1,int param_2);
bool __cdecl FUN_00411c15(int param_1,char *param_2,int param_3,int param_4,int param_5);
int __cdecl FUN_00411ca3(uint *param_1,uint param_2,int param_3,int *param_4,int param_5,int param_6,int *param_7);
__acrt_fp_class __cdecl __acrt_fp_classify(double *param_1);
void __cdecl FUN_00411dfe(uint *****param_1,uint param_2,int param_3,int param_4,undefined4 *param_5,char *param_6,int param_7);
uint __cdecl FUN_004132cc(uint param_1,uint param_2);
void __cdecl FUN_00413364(uint param_1,uint param_2,LPCSTR param_3,int param_4,LPWSTR param_5,int param_6);
FARPROC __fastcall FUN_0041338e(void *param_1);
FARPROC __fastcall FUN_004133b9(void *param_1);
FARPROC __thiscall FUN_004133e4(void *this,int param_1,LPCSTR param_2,int *param_3,int *param_4);
HINSTANCE__ * __cdecl try_load_library_from_system_directory(wchar_t *param_1);
int __thiscall FUN_00413514(void *this,undefined4 param_1);
void FUN_00413563(void);
void FUN_0041356f(DWORD param_1);
void FUN_0041357b(void);
void FUN_00413588(DWORD param_1);
void FUN_00413594(void);
void FUN_004135a0(void);
void __thiscall FID_conflict:___acrt_CompareStringEx@36(void *this,ushort *param_1,DWORD param_2,LPCWSTR param_3,int param_4,LPWSTR param_5,int param_6,undefined4 param_7,undefined4 param_8,undefined4 param_9);
void __thiscall ___acrt_LocaleNameToLCID@8(void *this,ushort *param_1,undefined4 param_2);
bool FUN_0041363a(void);
bool __fastcall FUN_0041365d(void *param_1);
undefined1 __cdecl ___acrt_uninitialize_winapi_thunks(char param_1);
undefined4 __cdecl FUN_004136d0(char *param_1,int param_2,int param_3);
uint __cdecl FUN_0041375f(uint param_1,uint param_2);
void __cdecl FUN_004137ef(uint param_1,uint param_2,LPCWSTR param_3,int param_4,LPSTR param_5,int param_6,LPCSTR param_7,LPBOOL param_8);
ushort * __cdecl FUN_00413860(ushort *param_1,ushort *param_2);
undefined4 * ___acrt_lowio_create_handle_array(void);
void __cdecl ___acrt_lowio_destroy_handle_array(LPCRITICAL_SECTION param_1);
undefined4 __cdecl ___acrt_lowio_ensure_fh_exists(uint param_1);
void FUN_004139e4(void);
void __cdecl FUN_004139ed(uint param_1);
void __cdecl ___acrt_lowio_unlock_fh(uint param_1);
undefined4 __cdecl FUN_00413a33(uint param_1);
undefined4 __cdecl FUN_00413ac4(uint param_1);
void FUN_00413b2e(void);
void FUN_00413bde(void);
void FUN_00413ce5(void);
undefined4 FUN_00413d1a(uint *param_1,undefined4 *param_2);
void FUN_00413d9f(void);
undefined4 __cdecl FUN_00413dab(uint param_1,int *param_2);
undefined4 __cdecl FUN_00413e4e(uint param_1,int param_2);
int FUN_00413eee(void);
void FUN_00413f90(void);
void __cdecl ___acrt_stdio_free_buffer_nolock(undefined4 *param_1);
void __cdecl __acrt_stdio_free_stream(undefined4 *param_1);
undefined8 __cdecl FUN_00414014(uint *param_1,undefined4 param_2,uint param_3,short param_4);
int __cdecl FUN_004140c6(uint *param_1,undefined1 (*param_2) [16],uint param_3,char *param_4,int param_5,size_t param_6,byte param_7,int param_8,int param_9,int *param_10);
void __cdecl FUN_00414402(undefined4 *param_1,char *param_2,uint param_3,char *param_4,int param_5,int param_6,char param_7,int param_8,int param_9,int *param_10);
undefined4 __cdecl FUN_00414492(char *param_1,uint param_2,int param_3,char param_4,int param_5,int *param_6,byte param_7,int *param_8);
void __cdecl FUN_004145d5(undefined4 *param_1,char *param_2,uint param_3,char *param_4,int param_5,size_t param_6,int param_7,int *param_8);
undefined4 __cdecl FUN_0041465e(char *param_1,uint param_2,size_t param_3,int *param_4,char param_5,int *param_6);
void __cdecl FUN_0041473e(undefined4 *param_1,char *param_2,uint param_3,char *param_4,int param_5,size_t param_6,char param_7,int param_8,int param_9,int *param_10);
undefined4 __cdecl FUN_00414805(int param_1,byte param_2,char *param_3,uint param_4,byte param_5);
void __cdecl shift_bytes(char *param_1,uint param_2,char *param_3,int param_4);
uint __cdecl FUN_004148ce(uint *param_1,undefined4 param_2,uint param_3,short param_4,int param_5);
int __cdecl FUN_00414961(double *param_1,undefined1 (*param_2) [16],uint param_3,char *param_4,int param_5,int param_6,size_t param_7,uint param_8,undefined4 param_9,int param_10,int *param_11);
int __thiscall FUN_00414ae1(void *this,int *param_1,byte *param_2,uint param_3,WCHAR param_4,int *param_5);
uint __cdecl FUN_00414c45(LPWSTR param_1,byte *param_2,uint param_3,int *param_4);
uint __cdecl FUN_00414d75(byte *param_1);
void __cdecl FUN_00414db6(uint *param_1,byte *param_2,uint param_3,uint *param_4,int param_5);
char FUN_00414f6f(char *param_1);
uint __cdecl FUN_00414f9b(undefined2 *param_1,byte *param_2,uint param_3,uint *param_4,int param_5);
int __thiscall FUN_00414fde(void *this,ushort *param_1,undefined4 *param_2,uint param_3,uint *param_4,int param_5);
int __cdecl __fileno(FILE *_File);
bool FUN_00415118(void);
void __cdecl FUN_0041512d(undefined2 param_1,FILE *param_2,int *param_3);
void __cdecl FUN_00415161(WCHAR param_1,FILE *param_2,int *param_3);
undefined4 __cdecl FUN_00415299(FILE *param_1);
uint __cdecl FUN_004152d7(FILE *param_1);
void __cdecl FUN_00415382(char param_1,FILE *param_2,int *param_3);
undefined4 FUN_004153c0(uint *param_1,undefined4 *param_2);
void FUN_00415456(void);
int __cdecl __commit(int _FileHandle);
void __cdecl FUN_004154df(DWORD *param_1,uint param_2,uint *param_3,int param_4,int *param_5);
char * __cdecl write_double_translated_unicode_nolock(char *param_1,uint param_2);
bool __cdecl FUN_00415912(uint param_1,int *param_2);
void __cdecl write_text_ansi_nolock(int param_1,char *param_2,uint param_3);
void __cdecl write_text_utf16le_nolock(int param_1,char *param_2,uint param_3);
void __cdecl write_text_utf8_nolock(int param_1,char *param_2,uint param_3);
int __cdecl FUN_00415c85(char *param_1,uint *param_2,uint param_3,int *param_4);
void FUN_00415d8e(void);
int __cdecl FUN_00415d96(char *param_1,uint *param_2,uint param_3,int *param_4);
uint __cdecl FUN_00415fb2(byte param_1,FILE *param_2,int *param_3);
undefined2 __cdecl FUN_004160a8(undefined2 param_1,FILE *param_2,int *param_3);
char __cdecl FUN_004161a2(undefined1 param_1,FILE *param_2,int *param_3);
bool __cdecl FUN_00416274(undefined2 param_1,FILE *param_2,int *param_3);
undefined1 __cdecl FUN_00416348(int *param_1);
void __cdecl FUN_004163d7(byte param_1,FILE *param_2,int *param_3);
void __cdecl FUN_004163e2(undefined2 param_1,FILE *param_2,int *param_3);
undefined8 __cdecl FUN_004163ed(uint param_1,undefined4 param_2,undefined4 param_3,PLARGE_INTEGER param_4,int *param_5);
void FUN_0041650a(void);
undefined8 __cdecl FUN_00416512(uint param_1,undefined4 param_2,undefined4 param_3,PLARGE_INTEGER param_4,int param_5);
undefined8 __cdecl FUN_00416595(uint param_1,undefined4 param_2,undefined4 param_3,PLARGE_INTEGER param_4);
undefined8 __cdecl FUN_004165d5(uint param_1,undefined4 param_2,undefined4 param_3,PLARGE_INTEGER param_4,int param_5);
void __cdecl ___acrt_stdio_allocate_buffer_nolock(undefined4 *param_1);
void __cdecl FUN_0041664f(int *param_1,ushort *param_2,uint param_3,char *param_4,int param_5,LPWSTR param_6,int param_7,uint param_8,int param_9);
void __cdecl ___acrt_LCMapStringA(int *param_1,ushort *param_2,uint param_3,char *param_4,int param_5,LPWSTR param_6,int param_7,uint param_8,int param_9);
uint FUN_004168ba(int *param_1);
void FUN_00416916(void);
_func_void_int ** __cdecl get_global_action_nolock(int param_1);
__crt_signal_action_t * __cdecl siglookup(int param_1,__crt_signal_action_t *param_2);
void ___acrt_get_sigabrt_handler(void);
void __cdecl FUN_004169b3(undefined4 param_1);
undefined4 __cdecl FUN_004169d1(int param_1);
void FUN_00416b5b(void);
bool FUN_00416bc3(void);
int __cdecl FUN_00416c40(short *param_1,int param_2,int param_3,int param_4);
uint __cdecl FUN_00416d47(uint param_1,uint param_2);
void __cdecl FUN_00416d5f(undefined4 *param_1,undefined4 *param_2);
int __cdecl FUN_00416f17(short *param_1,int param_2,uint param_3,int *param_4);
void __cdecl FUN_00416fcb(LPCWSTR param_1,wchar_t *param_2,int *param_3);
void __fastcall ~argument_list<>(undefined4 *param_1);
bool __thiscall <>::operator()(<> *this,wchar_t param_1);
undefined4 __fastcall expand_if_necessary(int *param_1);
void __cdecl FUN_0041720f(undefined4 *param_1,undefined4 *param_2);
void FUN_0041721a(int *param_1,undefined4 *param_2);
void FUN_0041725b(void);
void __fastcall FUN_00417267(undefined4 *param_1);
wchar_t * __cdecl CPtoLocaleName(int param_1);
int __cdecl getSystemCP(int param_1);
void __cdecl FUN_00417399(int param_1);
void __cdecl FUN_004173fc(int param_1);
int __cdecl FUN_004175a1(int param_1,char param_2,int param_3,undefined4 *param_4);
void FUN_004176f6(int param_1,undefined4 *param_2);
void FUN_00417775(void);
void FUN_0041777e(void);
undefined4 FUN_00417796(void);
void FUN_004177de(void);
void __cdecl FUN_004177f1(int param_1,int param_2);
wchar_t * __cdecl find_end_of_double_null_terminated_sequence(wchar_t *param_1);
uint * FUN_00417a46(void);
uint FUN_00417a94(void);
uint FUN_00417aa6(void);
void __cdecl FID_conflict:___acrt_locale_free_monetary(int param_1);
void __cdecl FID_conflict:___free_lconv_num(undefined4 *param_1);
void __cdecl FUN_00417c36(undefined4 *param_1,int param_2);
void __cdecl ___acrt_locale_free_time(undefined4 *param_1);
int __cdecl FUN_00417d40(ushort *param_1,ushort *param_2,int param_3);
void __cdecl FUN_00417d83(int *param_1,DWORD param_2,LPCSTR param_3,int param_4,LPWORD param_5,uint param_6,int param_7);
void __cdecl FUN_00417e81(int param_1);
void __cdecl FUN_00417efe(LPVOID param_1);
undefined * __cdecl ___acrt_locale_add_lc_time_reference(undefined **param_1);
void __cdecl ___acrt_locale_free_lc_time_if_unreferenced(undefined **param_1);
undefined * __cdecl ___acrt_locale_release_lc_time_reference(undefined **param_1);
void __cdecl FUN_004180c9(int param_1);
int FUN_0041814a(void);
void FUN_004181aa(void);
void FUN_004181b3(void);
undefined ** __cdecl __updatetlocinfoEx_nolock(undefined4 *param_1,undefined **param_2);
LPVOID __cdecl __recalloc_base(LPCVOID param_1,uint param_2,uint param_3);
void __cdecl FUN_004182a0(LPCVOID param_1,uint param_2,uint param_3);
undefined4 __cdecl ___acrt_execute_initializers(undefined4 *param_1,undefined4 *param_2);
undefined1 __cdecl ___acrt_execute_uninitializers(int param_1,int param_2);
bool __cdecl FUN_00418390(undefined4 param_1);
void __cdecl FUN_004183d0(undefined4 param_1);
uint FUN_004183f0(void);
void FUN_0041843e(void);
uint __cdecl FUN_00418450(_func_void_void_ptr_ulong_void_ptr *param_1);
void FUN_004184ac(void);
LPVOID __cdecl __realloc_base(LPVOID param_1,uint param_2);
void FUN_00418540(void);
float10 __cdecl FUN_00418559(double param_1,int param_2,uint param_3);
float10 __fastcall FUN_004194d0(undefined4 param_1,int param_2,undefined2 param_3,undefined4 param_4,undefined4 param_5,undefined4 param_6,undefined4 param_7,undefined4 param_8);
float10 __fastcall __startOneArgErrorHandling(undefined4 param_1,int param_2,ushort param_3,undefined4 param_4,undefined4 param_5,undefined4 param_6);
undefined4 FUN_0041955c(void);
uint __fastcall __fload_withFB(undefined4 param_1,int param_2);
void __fastcall __math_exit(undefined4 param_1,int param_2,undefined4 param_3,undefined4 param_4,undefined4 param_5);
undefined4 __cdecl FUN_004196c0(int param_1,int param_2,int param_3,uint param_4,undefined8 *param_5);
uint __cdecl FUN_004198c0(uint param_1);
uint FUN_004198f0(void);
uint FUN_00419ad0(void);
void __cdecl FUN_00419b80(uint param_1);
void __cdecl FUN_00419dd0(uint param_1);
undefined4 __cdecl FUN_00419ee0(uint *param_1);
bool __cdecl FUN_00419f00(uint *param_1);
undefined4 __cdecl FUN_00419f60(uint *param_1);
void __fastcall FUN_00419fc0(void *param_1);
float10 __cdecl FUN_0041a2b0(double param_1);
float10 __cdecl FUN_0041a2d0(double param_1);
undefined4 __cdecl FUN_0041a3ad(ushort *param_1);
undefined4 __cdecl ___acrt_DownlevelLocaleNameToLCID(ushort *param_1);
int __cdecl FUN_0041a430(ushort *param_1,ushort *param_2,int param_3);
undefined4 __cdecl FUN_0041a518(byte *param_1,uint param_2,undefined4 *param_3,int param_4);
undefined4 __cdecl FUN_0041a5c6(undefined4 param_1,undefined4 *param_2);
undefined4 __cdecl FUN_0041a5da(undefined4 *param_1,int param_2);
byte __cdecl FUN_0041a5fc(uint param_1);
wint_t __cdecl __putwch_nolock(wchar_t _WCh);
uint __thiscall FUN_0041a6df(void *this,int param_1,undefined4 param_2);
void __fastcall FUN_0041a780(void *param_1);
float10 __thiscall FUN_0041a79e(void *param_1,int param_2,undefined4 param_3);
void __cdecl FUN_0041a950(undefined1 *param_1,uint param_2,uint param_3,undefined *param_4);
char * __cdecl _strpbrk(char *_Str,char *_Control);
SIZE_T __cdecl __msize_base(LPCVOID param_1);
void __cdecl FUN_0041ae20(LPCVOID param_1);
void __cdecl FUN_0041ae30(undefined8 *param_1,undefined8 *param_2,undefined8 *param_3,int param_4);
void __cdecl FUN_0041b0d0(int param_1,int *param_2,ushort *param_3);
float10 __cdecl FUN_0041b210(double param_1);
uint __thiscall FUN_0041b27f(void *this,int param_1,uint param_2);
float10 __cdecl FUN_0041b340(int param_1,uint param_2);
int __cdecl ___ascii_strnicmp(char *_Str1,char *_Str2,size_t _MaxCount);
void __cdecl __dcrt_lowio_initialize_console_output(void);
bool ___dcrt_lowio_ensure_console_output_initialized(void);
void FID_conflict:___dcrt_terminate_console_output(void);
BOOL __cdecl ___dcrt_write_console(void *param_1,DWORD param_2,LPDWORD param_3);
void __cdecl guard_check_icall(void);
void FUN_0041b560(void);
float10 __cdecl FUN_0041b57e(double param_1);
void __CxxThrowException@8(int *param_1,byte *param_2);
ulonglong __cdecl FUN_0041bde0(uint *param_1,uint *param_2,uint param_3);
ulonglong __cdecl FUN_0041c360(uint *param_1,uint *param_2,uint param_3);
void * __cdecl _memset(void *_Dst,int _Val,size_t _Size);
void __cdecl _ValidateLocalCookies(int *param_1,int param_2);
undefined4 __cdecl __except_handler4(PEXCEPTION_RECORD param_1,PVOID param_2,int param_3);
uint ___vcrt_initialize(void);
undefined4 __cdecl ___vcrt_uninitialize(char param_1);
uint __cdecl ___std_type_info_compare(int param_1,int param_2);
void __cdecl ___std_exception_copy(int *param_1,int *param_2);
void __cdecl ___std_exception_destroy(undefined4 *param_1);
void __cdecl FUN_0041ccd2(undefined4 *param_1,undefined4 param_2,int param_3,undefined4 param_4,int param_5,int param_6);
void * __cdecl _CallCatchBlock2(EHRegistrationNode *param_1,_s_FuncInfo *param_2,void *param_3,int param_4,ulong param_5);
int __cdecl _CallSETranslator(EHExceptionRecord *param_1,EHRegistrationNode *param_2,void *param_3,void *param_4,_s_FuncInfo *param_5,int param_6,EHRegistrationNode *param_7);
void _JumpToContinuation(void *param_1,EHRegistrationNode *param_2);
void _UnwindNestedFrames(EHRegistrationNode *param_1,EHExceptionRecord *param_2);
void __cdecl __CatchGuardHandler(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3);
undefined4 * __cdecl __CreateFrameInfo(undefined4 *param_1,undefined4 param_2);
void __cdecl FUN_0041cf5e(int param_1);
undefined4 __cdecl __TranslatorGuardHandler(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3);
_EXCEPTION_DISPOSITION __cdecl FID_conflict:___CxxFrameHandler3(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,void *param_4);
void __cdecl ___DestructExceptionObject(int *param_1);
void _CallMemberFunction0(void *param_1,void *param_2);
undefined4 __cdecl __IsExceptionObjectToBeDestroyed(int param_1);
int __cdecl ___AdjustPointer(int param_1,int *param_2);
undefined4 __cdecl ___FrameUnwindFilter(undefined4 *param_1);
void Unwind@0041d1b6(void);
void __cdecl __local_unwind4(uint *param_1,int param_2,uint param_3);
void __fastcall _EH4_CallFilterFunc(undefined *param_1);
void __fastcall _EH4_TransferToHandler(undefined *UNRECOVERED_JUMPTABLE);
void __fastcall _EH4_GlobalUnwind2(PVOID param_1,PEXCEPTION_RECORD param_2);
void __fastcall _EH4_LocalUnwind(int param_1,uint param_2,undefined4 param_3,uint *param_4);
ushort * __cdecl FUN_0041d327(ushort *param_1,ushort param_2);
undefined1 (*) [16] __cdecl FUN_0041d3f0(undefined1 (*param_1) [16],byte param_2);
void __cdecl _CallDestructExceptionObject(int *param_1);
void __cdecl __global_unwind2(PVOID param_1);
void __cdecl __local_unwind2(int param_1,uint param_2);
undefined4 __fastcall __NLG_Notify1(undefined4 param_1);
void __NLG_Notify(ulong param_1);
void FUN_0041d6ab(void);
undefined4 __cdecl _ValidateScopeTableHandlers(PBYTE param_1,int param_2,int param_3);
undefined4 __cdecl __ValidateEH3RN(void *param_1);
void __cdecl ___except_validate_context_record(int param_1);
void __cdecl ___except_validate_jump_buffer(int param_1);
void FUN_0041db7a(undefined *param_1);
void ___vcrt_getptd(void);
LPVOID ___vcrt_getptd_noexit(void);
uint ___vcrt_initialize_ptd(void);
undefined4 ___vcrt_uninitialize_ptd(void);
undefined4 ___vcrt_initialize_locks(void);
undefined4 ___vcrt_uninitialize_locks(void);
char __cdecl FUN_0041dcef(int param_1,uint *param_2,uint *param_3,byte *param_4);
void __cdecl BuildCatchObjectInternal<>(EHExceptionRecord *param_1,void *param_2,_s_HandlerType *param_3,_s_CatchableType *param_4);
void __cdecl CatchIt<>(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,void *param_4,_s_FuncInfo *param_5,_s_HandlerType *param_6,_s_CatchableType *param_7,_s_TryBlockMapEntry *param_8,int param_9,EHRegistrationNode *param_10,uchar param_11,uchar param_12);
void __cdecl FUN_0041df46(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,void *param_4,_s_FuncInfo *param_5,uchar param_6,int param_7,EHRegistrationNode *param_8);
void __cdecl FUN_0041e2e5(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,void *param_4,_s_FuncInfo *param_5,int param_6,int param_7,EHRegistrationNode *param_8);
undefined4 __cdecl FID_conflict:___TypeMatch(byte *param_1,byte *param_2,byte *param_3);
_EXCEPTION_DISPOSITION __cdecl __InternalCxxFrameHandler<>(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,void *param_4,_s_FuncInfo *param_5,int param_6,EHRegistrationNode *param_7,uchar param_8);
exception * __thiscall FUN_0041e5ab(void *this,exception *param_1);
undefined4 * __fastcall FUN_0041e5c6(undefined4 *param_1);
bool __thiscall type_info::operator==(type_info *this,type_info *param_1);
void * __cdecl CallCatchBlock(EHExceptionRecord *param_1,EHRegistrationNode *param_2,_CONTEXT *param_3,_s_FuncInfo *param_4,void *param_5,int param_6,ulong param_7);
void FUN_0041e756(void);
void FUN_0041e7d2(undefined4 param_1);
void Catch_All@0041e7f2(void);
int __cdecl ExFilterRethrow(_EXCEPTION_POINTERS *param_1);
void __cdecl __FrameHandler3::FrameUnwindToEmptyState(EHRegistrationNode *param_1,void *param_2,_s_FuncInfo *param_3);
void __cdecl FUN_0041e86e(EHRegistrationNode *param_1,void *param_2,_s_FuncInfo *param_3,int param_4);
void FUN_0041e93c(void);
undefined4 __cdecl FUN_0041e956(int param_1,int *param_2);
void _CallMemberFunction1(void *param_1,void *param_2,void *param_3);
void _CallMemberFunction2(void *param_1,void *param_2,void *param_3,int param_4);
undefined4 __cdecl FUN_0041ea13(int param_1);
void __CallSettingFrame@12(undefined4 param_1,undefined4 param_2,int param_3);
HMODULE __cdecl FUN_0041ea6c(int *param_1,int *param_2);
void * __cdecl try_get_function(function_id param_1,char *param_2,module_id *param_3,module_id *param_4);
void __cdecl ___vcrt_FlsAlloc(undefined4 param_1);
void __cdecl ___vcrt_FlsFree(DWORD param_1);
void __cdecl ___vcrt_FlsGetValue(DWORD param_1);
void __cdecl ___vcrt_FlsSetValue(DWORD param_1,LPVOID param_2);
void __cdecl ___vcrt_InitializeCriticalSectionEx(LPCRITICAL_SECTION param_1,DWORD param_2,undefined4 param_3);
void FUN_0041ec97(void);
int __cdecl __FrameHandler3::GetCurrentState(EHRegistrationNode *param_1,void *param_2,_s_FuncInfo *param_3);
void __cdecl __FrameHandler3::SetState(EHRegistrationNode *param_1,_s_FuncInfo *param_2,int param_3);
BOOL IsProcessorFeaturePresent(DWORD ProcessorFeature);
void __EH_epilog3(void);
void __cdecl __EH_prolog3(int param_1);
void __cdecl __EH_prolog3_catch(int param_1);
longlong __fastcall __allshl(byte param_1,int param_2);
undefined8 __aulldvrm(uint param_1,uint param_2,uint param_3,uint param_4);
ulonglong __fastcall __aullshr(byte param_1,uint param_2);
undefined8 __allrem(uint param_1,uint param_2,uint param_3,uint param_4);
undefined8 __alldvrm(uint param_1,uint param_2,uint param_3,uint param_4);
PIMAGE_SECTION_HEADER __cdecl __FindPESection(PBYTE pImageBase,DWORD_PTR rva);
BOOL __cdecl __IsNonwritableInCurrentImage(PBYTE pTarget);
BOOL __cdecl __ValidateImageBase(PBYTE pImageBase);
int __cdecl __filter_x86_sse2_floating_point_exception_default(int param_1);
void FUN_0041f2e0(void);
void FUN_0041f310(void);
void FUN_0041f320(void);
void FUN_0041f330(void);
void FUN_0041f340(void);
void FUN_0041f350(void);
void FUN_0041f360(void);
void FUN_0041f370(void);
void FUN_0041f397(void);
void FUN_0041f3a1(void);
void FUN_0041f3ab(void);
void FUN_0041f3b5(void);
void FUN_0041f3bf(void);

